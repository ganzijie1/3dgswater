using Gsplat;
using UnityEngine;

[DisallowMultipleComponent]
public sealed class TrajectoryFlowNetBridge : MonoBehaviour
{
    private void OnEnable()
    {
        GsplatSettings.Instance.EnableCpuSortOptimization = false;
        var flowAnimator = GetComponent<GsplatTrajectoryFlow>();
        if (flowAnimator != null)
        {
            flowAnimator.ConfigureJstWaterVolumes();
        }

        Debug.Log("JST scene-specific TrajectoryFlowNet appearance transport enabled.");
    }

    private void Update()
    {
        var flowAnimator = GetComponent<GsplatTrajectoryFlow>();
        if (flowAnimator != null)
            flowAnimator.CameraInteracting =
                Input.GetMouseButton(0) || Input.GetMouseButton(1);
    }

    private void OnDisable()
    {
        var flowAnimator = GetComponent<GsplatTrajectoryFlow>();
        if (flowAnimator != null)
            flowAnimator.FieldTexture = null;
    }
}
