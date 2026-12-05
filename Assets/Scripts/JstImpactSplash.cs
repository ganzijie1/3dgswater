using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// Additive secondary droplets learned from the local impact FLIP/APIC solve.
/// This component never writes to the Gaussian renderer or its flow state.
/// Turning it off therefore restores the accepted scene exactly.
/// </summary>
[DisallowMultipleComponent]
public sealed class JstImpactSplash : MonoBehaviour
{
    const string ResourceName = "TrajectoryFlowNet/jst_impact_splash";
    const int MaximumParticles = 2048;
    const int MaximumFrames = 600;

    [Header("Reversible impact splash")]
    [SerializeField] bool splashEnabled = true;
    [SerializeField, Range(0.003f, 0.025f)] float dropletRadius = 0.0085f;
    [SerializeField, Range(0.1f, 1f)] float opacity = 0.56f;
    [SerializeField] KeyCode toggleKey = KeyCode.F8;
    [SerializeField] bool showRuntimeSwitch = true;

    Vector4[,,] samples;
    Matrix4x4[] matrices;
    Mesh dropletMesh;
    Material dropletMaterial;
    MaterialPropertyBlock properties;
    int particleCount;
    int frameCount;
    float framesPerSecond;
    bool fallbackLatched;
    string fallbackReason;
    double epoch;

    public bool SplashEnabled
    {
        get => splashEnabled && !fallbackLatched;
        set
        {
            splashEnabled = value;
            if (value && fallbackLatched)
                Debug.LogWarning($"JST_SPLASH_REENABLE_BLOCKED reason={fallbackReason}");
            else
                Debug.Log($"JST_SPLASH_SWITCH enabled={value}");
        }
    }

    public bool FallbackLatched => fallbackLatched;
    public string FallbackReason => fallbackReason ?? string.Empty;
    public int LastVisibleCount { get; private set; }

    void OnEnable()
    {
        epoch = Time.timeAsDouble;
        LoadAsset();
    }

    void OnDisable()
    {
        if (dropletMaterial != null)
            Destroy(dropletMaterial);
        if (dropletMesh != null)
            Destroy(dropletMesh);
        dropletMaterial = null;
        dropletMesh = null;
        samples = null;
    }

    void Update()
    {
        if (Input.GetKeyDown(toggleKey))
            SplashEnabled = !SplashEnabled;
    }

    void LateUpdate()
    {
        if (!SplashEnabled || samples == null || dropletMaterial == null)
        {
            LastVisibleCount = 0;
            return;
        }
        try
        {
            DrawSplash();
        }
        catch (Exception exception)
        {
            LatchFallback("render_exception_" + exception.GetType().Name);
            Debug.LogException(exception, this);
        }
    }

    void LoadAsset()
    {
        TextAsset asset = Resources.Load<TextAsset>(ResourceName);
        if (asset == null)
        {
            LatchFallback("missing_asset");
            return;
        }
        try
        {
            using var stream = new MemoryStream(asset.bytes, false);
            using var reader = new BinaryReader(stream);
            string magic = Encoding.ASCII.GetString(reader.ReadBytes(8));
            int version = reader.ReadInt32();
            particleCount = reader.ReadInt32();
            frameCount = reader.ReadInt32();
            framesPerSecond = reader.ReadSingle();
            Color waterColour = new(reader.ReadSingle(), reader.ReadSingle(), reader.ReadSingle(), opacity);
            long expected = 36L + (long)particleCount * frameCount * sizeof(float) * 4;
            if (magic != "JSTSPLH1" || version != 1 || particleCount <= 0
                || particleCount > MaximumParticles || frameCount < 3
                || frameCount > MaximumFrames || framesPerSecond <= 0
                || stream.Length != expected)
                throw new InvalidDataException("invalid_header");

            samples = new Vector4[particleCount, frameCount, 1];
            for (int p = 0; p < particleCount; ++p)
                for (int f = 0; f < frameCount; ++f)
                {
                    Vector4 value = new(reader.ReadSingle(), reader.ReadSingle(), reader.ReadSingle(), reader.ReadSingle());
                    if (!IsFinite(value) || Mathf.Abs(value.x) > 10 || Mathf.Abs(value.y) > 10 || Mathf.Abs(value.z) > 10)
                        throw new InvalidDataException("non_finite_or_unbounded_sample");
                    samples[p, f, 0] = value;
                }
            matrices = new Matrix4x4[particleCount];
            dropletMesh = BuildDropletMesh();
            Shader shader = Shader.Find("JST/ImpactSplashDroplet");
            if (shader == null)
                throw new InvalidDataException("missing_shader");
            dropletMaterial = new Material(shader) { name = "JST Impact Splash (Runtime)" };
            dropletMaterial.enableInstancing = true;
            properties = new MaterialPropertyBlock();
            properties.SetColor("_BaseColor", waterColour);
            Debug.Log($"JST_SPLASH_READY particles={particleCount} frames={frameCount} fps={framesPerSecond:F1} toggle={toggleKey}");
        }
        catch (Exception exception)
        {
            LatchFallback(exception.Message);
        }
    }

    void DrawSplash()
    {
        double elapsedFrames = (Time.timeAsDouble - epoch) * framesPerSecond;
        int visible = 0;
        for (int p = 0; p < particleCount; ++p)
        {
            // A deterministic stagger, not a random phase. Both ends of each
            // lifecycle are below the surface with zero alpha.
            double local = elapsedFrames + (long)p * 37L;
            local -= Math.Floor(local / frameCount) * frameCount;
            int f0 = Mathf.Clamp((int)local, 0, frameCount - 1);
            int f1 = (f0 + 1) % frameCount;
            float t = (float)(local - f0);
            Vector4 a = samples[p, f0, 0];
            Vector4 b = samples[p, f1, 0];
            Vector4 value = Vector4.LerpUnclamped(a, b, t);
            if (value.w <= 0.015f)
                continue;
            Vector3 localPosition = new(value.x, value.y, value.z);
            Vector3 nextPosition = new(b.x, b.y, b.z);
            Vector3 direction = nextPosition - localPosition;
            Quaternion rotation = direction.sqrMagnitude > 1e-8f
                ? Quaternion.FromToRotation(Vector3.up, direction.normalized)
                : Quaternion.identity;
            float stretch = Mathf.Clamp(1f + direction.magnitude * framesPerSecond * 0.65f, 1f, 2.8f);
            Vector3 scale = new Vector3(dropletRadius, dropletRadius * stretch, dropletRadius) * Mathf.Sqrt(value.w);
            Matrix4x4 localMatrix = Matrix4x4.TRS(localPosition, rotation, scale);
            matrices[visible++] = transform.localToWorldMatrix * localMatrix;
        }
        if (visible == 0)
        {
            LastVisibleCount = 0;
            return;
        }
        LastVisibleCount = visible;
        Graphics.DrawMeshInstanced(
            dropletMesh, 0, dropletMaterial, matrices, visible, properties,
            ShadowCastingMode.Off, false, gameObject.layer, null,
            LightProbeUsage.Off);
    }

    void LatchFallback(string reason)
    {
        fallbackLatched = true;
        fallbackReason = string.IsNullOrWhiteSpace(reason) ? "unknown" : reason;
        Debug.LogError($"JST_SPLASH_FALLBACK reason={fallbackReason}; baseline water remains active", this);
    }

    void OnGUI()
    {
        if (!showRuntimeSwitch)
            return;
        const float width = 220f;
        Rect rect = new(Screen.width - width - 18f, 18f, width, 34f);
        string label = fallbackLatched ? "Splash: baseline fallback" : (SplashEnabled ? "Splash: ON  (F8)" : "Splash: OFF  (F8)");
        bool next = GUI.Toggle(rect, SplashEnabled, label, GUI.skin.button);
        if (!fallbackLatched && next != SplashEnabled)
            SplashEnabled = next;
    }

    static bool IsFinite(Vector4 v) =>
        float.IsFinite(v.x) && float.IsFinite(v.y) && float.IsFinite(v.z) && float.IsFinite(v.w);

    static Mesh BuildDropletMesh()
    {
        var mesh = new Mesh { name = "JST Impact Droplet" };
        mesh.vertices = new[]
        {
            new Vector3(0,1,0), new Vector3(1,0,0), new Vector3(0,0,1),
            new Vector3(-1,0,0), new Vector3(0,0,-1), new Vector3(0,-1,0),
        };
        mesh.triangles = new[]
        {
            0,2,1, 0,3,2, 0,4,3, 0,1,4,
            5,1,2, 5,2,3, 5,3,4, 5,4,1,
        };
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();
        return mesh;
    }
}
