#ifndef GSPLAT_TRAJECTORY_FLOW_INCLUDED
#define GSPLAT_TRAJECTORY_FLOW_INCLUDED

int _TrajectoryFlowEnabled;
int _TrajectoryFlowPass;
int _TrajectoryFlowStateEnabled;
StructuredBuffer<float4> _TrajectoryFlowState;
StructuredBuffer<uint> _JstStaticMistMask;
int _JstStaticMistSuppressionEnabled;

float3 TfnTransformPoint(float3 p, float3 color, uint id, float phase)
{
    return p;
}

float4 TfnAppearanceState(uint id)
{
    return _TrajectoryFlowStateEnabled != 0
        ? _TrajectoryFlowState[id]
        : float4(float(id), float(id), 0.0, 0.0);
}

float3 TfnAdvectAppearance(float3 p, float3 color, uint id)
{
    if (_JstStaticMistSuppressionEnabled != 0)
    {
        uint rgb = _JstStaticMistMask[id];
        if (rgb != 0u)
            color *= float3(rgb & 255u, (rgb >> 8) & 255u, (rgb >> 16) & 255u) / 255.0;
    }
    return color;
}

float TfnOpacity(uint id, float3 originalCenter, float3 color,
    float sourceOpacity)
{
    if (_TrajectoryFlowPass != 0)
        return 0.0;
    float4 state = TfnAppearanceState(id);
    uint owner = (uint)round(state.w);
    // Negative blend is the waterfall's open outlet/source transition. It is
    // deliberately invisible; no bottom Gaussian is ever rendered on a path
    // back to the lip, so a reset band cannot enter the waterfall or sky.
    if (owner == 1u && state.z < 0.0)
        return 0.0;
    return 1.0;
}

void TfnUnscentedTransform(uint id, float3 color, float3 scale, float4 quat,
    inout float3 center, out SplatCovariance covariance)
{
    covariance = CalcCovariance(quat, scale);
    // Geometry and opacity are immutable. TrajectoryFlowNet transports only
    // original water appearance between strictly segmented source splats.
}

#endif
