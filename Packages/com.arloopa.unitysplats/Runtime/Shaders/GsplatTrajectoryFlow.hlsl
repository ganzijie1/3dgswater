#ifndef GSPLAT_TRAJECTORY_FLOW_INCLUDED
#define GSPLAT_TRAJECTORY_FLOW_INCLUDED

Texture2D<float4> _TrajectoryFlowField;
SamplerState sampler_TrajectoryFlowField;
int _TrajectoryFlowEnabled;
int _TrajectoryFlowPass;
int _TrajectoryFlowSinglePass;
int _TrajectoryFlowCameraInteracting;
int _TrajectoryFlowDebugMask;
float _TrajectoryFlowTime;
float4 _TrajectoryFlowParams;
float4 _TrajectoryFlowWaterfallCenter;
float4 _TrajectoryFlowWaterfallExtents;
float4 _TrajectoryFlowRiverCenter;
float4 _TrajectoryFlowRiverExtents;

float TfnHash(uint id)
{
    uint x = id * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return (float)(x & 0x00ffffffu) / 16777216.0;
}

float TfnBoxMask(float3 p, float3 center, float3 halfExtents)
{
    float3 q = abs(p - center) / max(halfExtents, 1e-4);
    return 1.0 - smoothstep(0.82, 1.0, max(q.x, max(q.y, q.z)));
}

float TfnWaterColorMask(float3 color)
{
    float cyan = smoothstep(0.14, 0.27, color.b - color.r)
        * smoothstep(0.075, 0.18, color.g - color.r)
        * smoothstep(-0.055, 0.025, color.b - color.g)
        * smoothstep(0.40, 0.58, color.b);
    float brightness = dot(color, float3(0.2126, 0.7152, 0.0722));
    float foam = smoothstep(0.72, 0.91, brightness)
        * smoothstep(0.025, 0.095, min(color.g, color.b) - color.r);
    return saturate(max(cyan, foam));
}

float2 TfnSampleTrajectoryField(float2 uv)
{
    float4 f = _TrajectoryFlowField.SampleLevel(
        sampler_TrajectoryFlowField, saturate(uv), 0.0);
    return f.xy + 0.35 * f.zw;
}

float3 TfnVelocity(float3 p, float3 color, out float mask)
{
    float waterfall = TfnBoxMask(
        p, _TrajectoryFlowWaterfallCenter.xyz, _TrajectoryFlowWaterfallExtents.xyz);
    float river = TfnBoxMask(
        p, _TrajectoryFlowRiverCenter.xyz, _TrajectoryFlowRiverExtents.xyz);
    float waterColor = step(0.55, TfnWaterColorMask(color));
    mask = step(0.02, max(waterfall, river)) * waterColor;

    float2 waterfallUv = float2(
        0.5 + 0.5 * (p.x - _TrajectoryFlowWaterfallCenter.x)
            / _TrajectoryFlowWaterfallExtents.x,
        0.5 + 0.5 * (p.y - _TrajectoryFlowWaterfallCenter.y)
            / _TrajectoryFlowWaterfallExtents.y);
    float2 riverUv = float2(
        0.5 + 0.5 * (p.x - _TrajectoryFlowRiverCenter.x)
            / _TrajectoryFlowRiverExtents.x,
        0.5 + 0.5 * (p.z - _TrajectoryFlowRiverCenter.z)
            / _TrajectoryFlowRiverExtents.z);
    float2 wf = TfnSampleTrajectoryField(waterfallUv) * _TrajectoryFlowParams.w;
    float2 rf = TfnSampleTrajectoryField(riverUv) * _TrajectoryFlowParams.w;
    float3 fallVelocity = normalize(float3(wf.x * 0.03, -1.0, wf.y * 0.015));
    float3 riverVelocity = normalize(float3(
        rf.x * 0.38, rf.y * 0.05, -1.0 + rf.y * 0.22));
    float riverOnly = river * (1.0 - saturate(waterfall * 1.5));
    float sum = max(waterfall + riverOnly, 1e-4);
    return mask * (fallVelocity * waterfall + riverVelocity * riverOnly) / sum;
}

float TfnPhase(uint id)
{
    return frac(_TrajectoryFlowTime * _TrajectoryFlowParams.x
        + TfnHash(id) * _TrajectoryFlowParams.z);
}

float3 TfnTransformPoint(float3 p, float3 color, uint id, float phase)
{
    float mask;
    float3 velocity = TfnVelocity(p, color, mask);
    if (_TrajectoryFlowSinglePass != 0)
    {
        float3 flowDirection = normalize(velocity + float3(1e-4, 1e-4, 1e-4));
        float spatialPhase = dot(p, flowDirection) * 0.11;
        float forwardPhase = frac(phase + spatialPhase);
        return p + velocity * (_TrajectoryFlowParams.y * (forwardPhase - 0.5));
    }
    float path = _TrajectoryFlowPass == 0 ? phase : -(1.0 - phase);
    return p + velocity * (_TrajectoryFlowParams.y * path);
}

float3 TfnAdvectAppearance(float3 p, float3 color, uint id)
{
    float mask;
    float3 velocity = TfnVelocity(p, color, mask);
    if (_TrajectoryFlowEnabled == 0 || mask < 0.5)
        return color;

    float3 direction = normalize(velocity + float3(1e-4, 1e-4, 1e-4));
    float alongFlow = dot(p, direction);
    float travel = alongFlow * 2.4
        - _TrajectoryFlowTime * _TrajectoryFlowParams.x * 7.0;
    float detail = 0.62 * sin(travel)
        + 0.38 * sin(travel * 2.31 + 1.2);
    float highlight = 0.5 + 0.5 * detail;
    float luminanceGain = lerp(0.955, 1.075, highlight);
    float3 foamTint = float3(0.018, 0.035, 0.045)
        * smoothstep(0.55, 0.96, highlight);
    return saturate(color * luminanceGain + foamTint);
}

float TfnOpacity(uint id, float3 originalCenter, float3 color, float sourceOpacity)
{
    if (_TrajectoryFlowSinglePass != 0)
        return _TrajectoryFlowPass == 0 ? 1.0 : 0.0;

    float waterMask;
    TfnVelocity(originalCenter, color, waterMask);
    float phase = TfnPhase(id);
    float angle = 0.5 * UNITY_PI * phase;
    float s = sin(angle);
    float forwardWeight = 1.0 - s * s;
    float backwardWeight = (1.0 - forwardWeight)
        / max(1.0 - saturate(sourceOpacity) * forwardWeight, 1e-3);
    return _TrajectoryFlowPass == 0
        ? lerp(1.0, forwardWeight, waterMask)
        : backwardWeight * waterMask;
}

void TfnUnscentedTransform(uint id, float3 color, float3 scale, float4 quat,
    inout float3 center, out SplatCovariance covariance)
{
    float centerMask;
    TfnVelocity(center, color, centerMask);
    covariance = CalcCovariance(quat, scale);
    if (_TrajectoryFlowEnabled == 0 || centerMask < 0.001)
        return;

    float phase = TfnPhase(id);
    float3 advectedCenter = TfnTransformPoint(center, color, id, phase);
    float3 centerDelta = advectedCenter - center;
    float centerDistance = length(centerDelta);
    if (centerDistance > 0.065)
        centerDelta *= 0.065 / centerDistance;
    center += _TrajectoryFlowCameraInteracting != 0 ? 0.0 : centerDelta;
}

#endif
