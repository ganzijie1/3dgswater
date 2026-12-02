#ifndef GSPLAT_MAKE_IT_FLOW_INCLUDED
#define GSPLAT_MAKE_IT_FLOW_INCLUDED

Texture2D<float4> _MakeItFlowField;
SamplerState sampler_MakeItFlowField;
int _MakeItFlowEnabled;
int _MakeItFlowPass;
int _MakeItFlowSinglePass;
float _MakeItFlowTime;
float4 _MakeItFlowParams; // loop speed, displacement, random phase, neural gain
float4 _MakeItFlowWaterfallCenter;
float4 _MakeItFlowWaterfallExtents;
float4 _MakeItFlowRiverCenter;
float4 _MakeItFlowRiverExtents;

float MifHash(uint id)
{
    uint x = id * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return (float)(x & 0x00ffffffu) / 16777216.0;
}

float MifBoxMask(float3 p, float3 center, float3 halfExtents)
{
    float3 q = abs(p - center) / max(halfExtents, 1e-4);
    return 1.0 - smoothstep(0.82, 1.0, max(q.x, max(q.y, q.z)));
}

float MifWaterColorMask(float3 color)
{
    // Include both the cyan body and its bright foam. The second gate admits nearly
    // neutral highlights only when they still lean blue/green, so tan rocks stay fixed.
    float cyan = smoothstep(0.065, 0.18, color.b - color.r)
        * smoothstep(0.035, 0.14, color.g - color.r)
        * smoothstep(0.30, 0.52, color.b);
    float brightness = dot(color, float3(0.2126, 0.7152, 0.0722));
    float foam = smoothstep(0.64, 0.88, brightness)
        * smoothstep(0.005, 0.075, min(color.g, color.b) - color.r);
    return saturate(max(cyan, foam));
}

float2 MifSampleTrajectoryField(float2 uv)
{
    float4 f = _MakeItFlowField.SampleLevel(sampler_MakeItFlowField, saturate(uv), 0.0);
    return f.xy + 0.35 * f.zw;
}

float3 MifVelocity(float3 p, float3 color, out float mask)
{
    float waterfall = MifBoxMask(p, _MakeItFlowWaterfallCenter.xyz,
        _MakeItFlowWaterfallExtents.xyz);
    float river = MifBoxMask(p, _MakeItFlowRiverCenter.xyz, _MakeItFlowRiverExtents.xyz);
    // Once a splat is classified as water, move it coherently. A soft fractional mask
    // made pale and dark parts of the same surface appear frozen beside one another.
    float waterColor = step(0.055, MifWaterColorMask(color));
    mask = step(0.02, max(waterfall, river)) * waterColor;

    float2 waterfallUv = float2(
        0.5 + 0.5 * (p.x - _MakeItFlowWaterfallCenter.x) / _MakeItFlowWaterfallExtents.x,
        0.5 + 0.5 * (p.y - _MakeItFlowWaterfallCenter.y) / _MakeItFlowWaterfallExtents.y);
    float2 riverUv = float2(
        0.5 + 0.5 * (p.x - _MakeItFlowRiverCenter.x) / _MakeItFlowRiverExtents.x,
        0.5 + 0.5 * (p.z - _MakeItFlowRiverCenter.z) / _MakeItFlowRiverExtents.z);
    float2 wf = MifSampleTrajectoryField(waterfallUv) * _MakeItFlowParams.w;
    float2 rf = MifSampleTrajectoryField(riverUv) * _MakeItFlowParams.w;
    float3 fallVelocity = normalize(float3(wf.x * 0.28, -1.0 + wf.y * 0.12, wf.y * 0.18));
    float3 riverVelocity = normalize(float3(rf.x * 0.38, rf.y * 0.05, -1.0 + rf.y * 0.22));
    float sum = max(waterfall + river, 1e-4);
    return mask * (fallVelocity * waterfall + riverVelocity * river) / sum;
}

float MifPhase(uint id)
{
    return frac(_MakeItFlowTime * _MakeItFlowParams.x + MifHash(id) * _MakeItFlowParams.z);
}

float3 MifTransformPoint(float3 p, float3 color, uint id, float phase)
{
    float mask;
    float3 velocity = MifVelocity(p, color, mask);
    if (_MakeItFlowSinglePass != 0)
    {
        // Stable Eulerian loop: the learned trajectory direction determines the travelling
        // wave axis, while sine makes the deformation continuous at the loop boundary.
        // This avoids the transparent depth-order conflict of two displaced splat copies.
        float spatialPhase = dot(p, normalize(velocity + float3(1e-4, 1e-4, 1e-4))) * 0.075;
        float path = 0.5 * sin(2.0 * UNITY_PI * (phase + spatialPhase));
        return p + velocity * (_MakeItFlowParams.y * path);
    }
    float path = _MakeItFlowPass == 0 ? phase : -(1.0 - phase);
    return p + velocity * (_MakeItFlowParams.y * path);
}

float MifOpacity(uint id, float3 originalCenter, float3 color, float sourceOpacity)
{
    if (_MakeItFlowSinglePass != 0)
        return _MakeItFlowPass == 0 ? 1.0 : 0.0;

    float waterMask;
    MifVelocity(originalCenter, color, waterMask);
    float phase = MifPhase(id);
    float angle = 0.5 * UNITY_PI * phase;
    float s = sin(angle);
    float forwardWeight = 1.0 - s * s;
    // Alpha compositing is multiplicative, not an arithmetic sum. Choose the second
    // trajectory's weight so two coincident copies preserve the source opacity:
    // A*w0 + A*w1 - (A*w0)*(A*w1) = A. This removes dark holes during cross-fade.
    float backwardWeight = (1.0 - forwardWeight)
        / max(1.0 - saturate(sourceOpacity) * forwardWeight, 1e-3);

    // Static Gaussians are emitted exactly once. Only segmented water participates
    // in the two-trajectory cross-fade required for seamless looping.
    return _MakeItFlowPass == 0
        ? lerp(1.0, forwardWeight, waterMask)
        : backwardWeight * waterMask;
}

void MifUnscentedTransform(uint id, float3 color, float3 scale, float4 quat,
    inout float3 center, out SplatCovariance covariance)
{
    float centerMask;
    MifVelocity(center, color, centerMask);
    if (_MakeItFlowEnabled == 0 || centerMask < 0.001)
    {
        covariance = CalcCovariance(quat, scale);
        return;
    }

    // Seven-point UT in 3D. The center sigma point has zero covariance weight for
    // lambda=0; the six +/-sqrt(3) points reconstruct the source covariance exactly.
    float3x3 rotation = QuatToMat3(quat);
    float sigma = 1.7320508075688772;
    float phase = MifPhase(id);
    float3 sx = rotation[0] * scale.x * sigma;
    float3 sy = rotation[1] * scale.y * sigma;
    float3 sz = rotation[2] * scale.z * sigma;
    float3 points[6];
    points[0] = MifTransformPoint(center + sx, color, id, phase);
    points[1] = MifTransformPoint(center - sx, color, id, phase);
    points[2] = MifTransformPoint(center + sy, color, id, phase);
    points[3] = MifTransformPoint(center - sy, color, id, phase);
    points[4] = MifTransformPoint(center + sz, color, id, phase);
    points[5] = MifTransformPoint(center - sz, color, id, phase);

    float3 transformedMean = 0.0;
    [unroll] for (int i = 0; i < 6; ++i)
        transformedMean += points[i] / 6.0;

    float3x3 c = (float3x3)0.0;
    [unroll] for (int j = 0; j < 6; ++j)
    {
        float3 d = points[j] - transformedMean;
        c += float3x3(
            d.x * d.x, d.x * d.y, d.x * d.z,
            d.y * d.x, d.y * d.y, d.y * d.z,
            d.z * d.x, d.z * d.y, d.z * d.z) / 6.0;
    }
    center = transformedMean;
    covariance.covA = float3(c[0][0], c[0][1], c[0][2]);
    covariance.covB = float3(c[1][1], c[1][2], c[2][2]);
}

#endif
