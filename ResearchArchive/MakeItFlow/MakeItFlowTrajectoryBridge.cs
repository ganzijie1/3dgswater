using Gsplat;
using UnityEngine;

[DisallowMultipleComponent]
public sealed class MakeItFlowTrajectoryBridge : MonoBehaviour
{
    private const int Resolution = 64;
    private static readonly int FieldId = Shader.PropertyToID("_MakeItFlowField");

    private Texture2D fieldTexture;
    private Color[] pixels;
    private TrajectoryFlowNetField trajectoryFlowNet;
    private int lastFrame = -1;

    private static void ApplyVisibleFlowSettings(GsplatMakeItFlow flowAnimator)
    {
        if (flowAnimator == null)
            return;
        flowAnimator.LoopSpeed = 0.36f;
        flowAnimator.Displacement = 0.42f;
        flowAnimator.RandomPhase = 0.02f;
    }

    private void OnEnable()
    {
        // This machine uses the CPU sorting fallback. Its spatial-culling path reports a
        // transient visible count of zero when Unity changes the preferred Scene/Game camera,
        // which suppresses the entire Gaussian draw for one frame. Full-order CPU sorting
        // keeps the last valid order while the replacement sort is being prepared.
        GsplatSettings.Instance.EnableCpuSortOptimization = false;

        var flowAnimator = GetComponent<GsplatMakeItFlow>();
        if (flowAnimator != null)
        {
            ApplyVisibleFlowSettings(flowAnimator);
            flowAnimator.WaterfallCenter = new Vector3(-4.55f, 3.5f, 0f);
            flowAnimator.WaterfallHalfExtents = new Vector3(2.75f, 4.4f, 20f);
            flowAnimator.RiverCenter = new Vector3(0f, 0.35f, 0f);
            flowAnimator.RiverHalfExtents = new Vector3(17f, 1.6f, 18.5f);
        }

        trajectoryFlowNet = TrajectoryFlowNetField.Load();
        if (trajectoryFlowNet == null)
        {
            enabled = false;
            return;
        }

        fieldTexture = new Texture2D(Resolution, Resolution, TextureFormat.RGBAHalf, false, true)
        {
            name = "TrajectoryFlowNet Net1+Net2 Make It Flow Field",
            filterMode = FilterMode.Bilinear,
            wrapMode = TextureWrapMode.Clamp
        };
        pixels = new Color[Resolution * Resolution];
        UploadFrame(trajectoryFlowNet.GetFrame(Time.time));
        var renderer = GetComponent<GsplatRenderer>();
        if (renderer != null && renderer.GsplatAsset != null)
            Debug.Log($"Make It Flow source bounds: {renderer.GsplatAsset.Bounds}");
        Debug.Log($"Make It Flow trajectory bridge active: TrajectoryFlowNet SHA256={trajectoryFlowNet.AssetSha256}");
    }

    private void Update()
    {
        var flowAnimator = GetComponent<GsplatMakeItFlow>();
        ApplyVisibleFlowSettings(flowAnimator);
        if (flowAnimator != null)
            flowAnimator.CameraInteracting = Input.GetMouseButton(0) || Input.GetMouseButton(1);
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
                trajectoryFlowNet.SampleNearest(u, v, frame, out Vector2 flow, out Vector2 trajectory);
                pixels[y * Resolution + x] = new Color(flow.x, flow.y, trajectory.x, trajectory.y);
            }
        }
        fieldTexture.SetPixels(pixels);
        fieldTexture.Apply(false, false);
        Shader.SetGlobalTexture(FieldId, fieldTexture);
        lastFrame = frame;
    }

    private void OnDisable()
    {
        Shader.SetGlobalTexture(FieldId, Texture2D.blackTexture);
        if (fieldTexture != null)
            Destroy(fieldTexture);
        fieldTexture = null;
    }
}
