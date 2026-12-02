using Gsplat;
using UnityEngine;

[DisallowMultipleComponent]
public sealed class TrajectoryFlowNetBridge : MonoBehaviour
{
    private const int Resolution = 64;
    private static readonly int FieldId = Shader.PropertyToID("_TrajectoryFlowField");

    private Texture2D fieldTexture;
    private Color[] pixels;
    private TrajectoryFlowNetField trajectoryFlowNet;
    private int lastFrame = -1;

    private static void ApplyVisibleFlowSettings(GsplatTrajectoryFlow flowAnimator)
    {
        if (flowAnimator == null)
            return;
        flowAnimator.LoopSpeed = 0.36f;
        flowAnimator.Displacement = 0.42f;
        flowAnimator.RandomPhase = 0.02f;
    }

    private void OnEnable()
    {
        GsplatSettings.Instance.EnableCpuSortOptimization = false;
        var flowAnimator = GetComponent<GsplatTrajectoryFlow>();
        if (flowAnimator != null)
        {
            ApplyVisibleFlowSettings(flowAnimator);
            flowAnimator.ConfigureJstWaterVolumes();
        }

        trajectoryFlowNet = TrajectoryFlowNetField.Load();
        if (trajectoryFlowNet == null)
        {
            enabled = false;
            return;
        }

        fieldTexture = new Texture2D(
            Resolution, Resolution, TextureFormat.RGBAHalf, false, true)
        {
            name = "TrajectoryFlowNet Net1+Net2 Gaussian Water Field",
            filterMode = FilterMode.Bilinear,
            wrapMode = TextureWrapMode.Clamp
        };
        if (flowAnimator != null)
            flowAnimator.FieldTexture = fieldTexture;
        pixels = new Color[Resolution * Resolution];
        UploadFrame(trajectoryFlowNet.GetFrame(Time.time));
        Debug.Log($"TrajectoryFlowNet direct Gaussian water deformation active: SHA256={trajectoryFlowNet.AssetSha256}");
    }

    private void Update()
    {
        var flowAnimator = GetComponent<GsplatTrajectoryFlow>();
        ApplyVisibleFlowSettings(flowAnimator);
        if (flowAnimator != null)
            flowAnimator.CameraInteracting =
                Input.GetMouseButton(0) || Input.GetMouseButton(1);
        if (fieldTexture == null || trajectoryFlowNet == null)
            return;
        int frame = trajectoryFlowNet.GetFrame(Time.time);
        if (frame != lastFrame)
            UploadFrame(frame);
    }

    private void UploadFrame(int frame)
    {
        for (int y = 0; y < Resolution; ++y)
        {
            float v = y / (float)(Resolution - 1);
            for (int x = 0; x < Resolution; ++x)
            {
                float u = x / (float)(Resolution - 1);
                trajectoryFlowNet.SampleNearest(
                    u, v, frame, out Vector2 flow, out Vector2 trajectory);
                pixels[y * Resolution + x] =
                    new Color(flow.x, flow.y, trajectory.x, trajectory.y);
            }
        }
        fieldTexture.SetPixels(pixels);
        fieldTexture.Apply(false, false);
        Shader.SetGlobalTexture(FieldId, fieldTexture);
        lastFrame = frame;
    }

    private void OnDisable()
    {
        var flowAnimator = GetComponent<GsplatTrajectoryFlow>();
        if (flowAnimator != null)
            flowAnimator.FieldTexture = null;
        Shader.SetGlobalTexture(FieldId, Texture2D.blackTexture);
        if (fieldTexture != null)
            Destroy(fieldTexture);
        fieldTexture = null;
    }
}
