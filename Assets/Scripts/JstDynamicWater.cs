using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

public sealed class JstDynamicWater : MonoBehaviour
{
    [Header("Shallow-water grid")]
    [SerializeField, Range(32, 128)] private int columns = 72;
    [SerializeField, Range(48, 160)] private int rows = 112;
    [SerializeField] private float width = 10.8f;
    [SerializeField] private float length = 16.5f;
    [SerializeField] private float meanDepth = 0.42f;
    [SerializeField] private float gravity = 4.8f;
    [SerializeField] private float flowSpeed = 0.85f;
    [SerializeField] private float damping = 0.993f;
    [SerializeField] private float heightScale = 0.62f;

    [Header("TrajectoryFlowNet forcing")]
    [SerializeField] private float flowNetworkGain = 0.95f;
    [SerializeField] private float trajectoryNetworkGain = 0.35f;

    private Mesh mesh;
    private Vector3[] vertices;
    private Vector3[] normals;
    private float[] heightField;
    private float[] velocityX;
    private float[] velocityZ;
    private float[] nextHeight;
    private float[] nextVelocityX;
    private float[] nextVelocityZ;
    private float[] neuralVelocityX;
    private float[] neuralVelocityZ;
    private Color[] flowColors;
    private bool[] fluid;
    private float accumulator;
    private int simulationSteps;
    private bool rangeLogged;
    private TrajectoryFlowNetField trajectoryFlowNet;
    private float maxNeuralSpeed;
    private bool neuralForcingAppliedLogged;
    private bool updateStateLogged;
    private int measuredFrames;
    private float measurementStart;
    private int lastNeuralFrame = -1;

    private int Stride => columns + 1;

    private void OnEnable()
    {
        Application.runInBackground = true;
        accumulator = 0f;
        simulationSteps = 0;
        rangeLogged = false;
        maxNeuralSpeed = 0f;
        neuralForcingAppliedLogged = false;
        updateStateLogged = false;
        measuredFrames = 0;
        lastNeuralFrame = -1;
        measurementStart = Time.realtimeSinceStartup;
        trajectoryFlowNet = TrajectoryFlowNetField.Load();
        if (trajectoryFlowNet != null)
        {
            trajectoryFlowNet.Sample(0.5f, 0.92f, 0.1f, out Vector2 flowProbe, out Vector2 trajectoryProbe);
            Debug.Log($"TrajectoryFlowNet forcing probe: Net2=({flowProbe.x:F4}, {flowProbe.y:F4}), " +
                      $"Net1=({trajectoryProbe.x:F4}, {trajectoryProbe.y:F4})");
        }
        BuildSurface();
    }

    private void Update()
    {
        measuredFrames++;
        if (measuredFrames == 30)
        {
            float elapsed = Mathf.Max(0.001f, Time.realtimeSinceStartup - measurementStart);
            Debug.Log($"JST water cached-TrajectoryFlowNet 30-frame rate: {measuredFrames / elapsed:F1} fps");
        }
        if (!updateStateLogged)
        {
            Debug.Log($"JST water update state: playing={Application.isPlaying}, enabled={enabled}, " +
                      $"deltaTime={Time.deltaTime:F6}, timeScale={Time.timeScale:F3}, meshReady={mesh != null}");
            updateStateLogged = true;
        }
        if (mesh == null || !Application.isPlaying)
            return;

        accumulator += Mathf.Min(Time.deltaTime, 1f / 15f);
        UpdateNeuralVelocityField(Time.time);
        const float step = 1f / 30f;
        while (accumulator >= step)
        {
            Simulate(step);
            simulationSteps++;
            accumulator -= step;
        }
        UpdateMesh();
        if (!rangeLogged && simulationSteps >= 120)
        {
            LogSimulationRange();
            rangeLogged = true;
        }
    }

    private void BuildSurface()
    {
        columns = Mathf.Clamp(columns, 32, 128);
        rows = Mathf.Clamp(rows, 48, 160);
        int count = Stride * (rows + 1);
        vertices = new Vector3[count];
        normals = new Vector3[count];
        heightField = new float[count];
        velocityX = new float[count];
        velocityZ = new float[count];
        nextHeight = new float[count];
        nextVelocityX = new float[count];
        nextVelocityZ = new float[count];
        neuralVelocityX = new float[count];
        neuralVelocityZ = new float[count];
        flowColors = new Color[count];
        fluid = new bool[count];
        var uv = new Vector2[count];

        for (int z = 0; z <= rows; z++)
        {
            float nz = z / (float)rows;
            for (int x = 0; x <= columns; x++)
            {
                float nx = x / (float)columns;
                int i = z * Stride + x;
                float px = (nx - 0.5f) * width;
                float pz = (nz - 0.5f) * length;
                fluid[i] = IsChannel(nx, nz);
                vertices[i] = new Vector3(px, 0f, pz);
                normals[i] = Vector3.up;
                uv[i] = new Vector2(nx, nz);
                flowColors[i] = new Color(0.5f, 0f, 0.5f, 1f);
                velocityZ[i] = fluid[i] ? -flowSpeed : 0f;
                heightField[i] = 0f;
            }
        }

        var triangles = new List<int>(columns * rows * 6);
        for (int z = 0; z < rows; z++)
        {
            for (int x = 0; x < columns; x++)
            {
                int i = z * Stride + x;
                bool cellFluid = IsChannel((x + 0.5f) / columns, (z + 0.5f) / rows);
                if (!cellFluid || !fluid[i] || !fluid[i + 1] || !fluid[i + Stride] || !fluid[i + Stride + 1])
                    continue;
                triangles.Add(i);
                triangles.Add(i + Stride);
                triangles.Add(i + 1);
                triangles.Add(i + 1);
                triangles.Add(i + Stride);
                triangles.Add(i + Stride + 1);
            }
        }

        mesh = new Mesh { name = "JST Shallow Water Height Field", indexFormat = IndexFormat.UInt32 };
        mesh.MarkDynamic();
        mesh.vertices = vertices;
        mesh.normals = normals;
        mesh.uv = uv;
        mesh.colors = flowColors;
        mesh.SetTriangles(triangles, 0);
        mesh.RecalculateBounds();

        MeshFilter filter = GetComponent<MeshFilter>();
        if (filter == null) filter = gameObject.AddComponent<MeshFilter>();
        filter.sharedMesh = mesh;
        MeshRenderer meshRenderer = GetComponent<MeshRenderer>();
        if (meshRenderer == null) meshRenderer = gameObject.AddComponent<MeshRenderer>();
        meshRenderer.sharedMaterial = JstWaterMaterial.Create(false);
        meshRenderer.shadowCastingMode = ShadowCastingMode.Off;
        meshRenderer.receiveShadows = false;
    }

    private bool IsChannel(float x, float z)
    {
        float center = 0.5f;
        float halfWidth = Mathf.Lerp(0.40f, 0.30f, z);
        bool insideBanks = Mathf.Abs(x - center) < halfWidth;
        bool rockA = new Vector2((x - 0.31f) / 0.11f, (z - 0.34f) / 0.13f).sqrMagnitude < 1f;
        bool rockB = new Vector2((x - 0.69f) / 0.12f, (z - 0.56f) / 0.10f).sqrMagnitude < 1f;
        bool rockC = new Vector2((x - 0.48f) / 0.08f, (z - 0.18f) / 0.085f).sqrMagnitude < 1f;
        return insideBanks && !rockA && !rockB && !rockC;
    }

    private void Simulate(float dt)
    {
        float dx = width / columns;
        float dz = length / rows;
        for (int z = 1; z < rows; z++)
        {
            for (int x = 1; x < columns; x++)
            {
                int i = z * Stride + x;
                if (!fluid[i])
                {
                    nextHeight[i] = 0f;
                    nextVelocityX[i] = 0f;
                    nextVelocityZ[i] = 0f;
                    continue;
                }

                int left = i - 1;
                int right = i + 1;
                int back = i - Stride;
                int forward = i + Stride;
                float hL = fluid[left] ? heightField[left] : heightField[i];
                float hR = fluid[right] ? heightField[right] : heightField[i];
                float hB = fluid[back] ? heightField[back] : heightField[i];
                float hF = fluid[forward] ? heightField[forward] : heightField[i];

                float u = velocityX[i] - gravity * dt * (hR - hL) / (2f * dx);
                float v = velocityZ[i] - gravity * dt * (hF - hB) / (2f * dz);
                u *= damping;
                v = Mathf.Lerp(v * damping, -flowSpeed, dt * 0.75f);

                if (trajectoryFlowNet != null)
                {
                    u += neuralVelocityX[i] * dt;
                    v += neuralVelocityZ[i] * dt;
                    if (!neuralForcingAppliedLogged)
                    {
                        Debug.Log($"TrajectoryFlowNet forcing applied to shallow-water velocity: " +
                                  $"cell=({x},{z}), force=({neuralVelocityX[i]:F4},{neuralVelocityZ[i]:F4})");
                        neuralForcingAppliedLogged = true;
                    }
                }

                float uL = fluid[left] ? velocityX[left] : 0f;
                float uR = fluid[right] ? velocityX[right] : 0f;
                float vB = fluid[back] ? velocityZ[back] : 0f;
                float vF = fluid[forward] ? velocityZ[forward] : 0f;
                float divergence = (uR - uL) / (2f * dx) + (vF - vB) / (2f * dz);
                float laplacian = hL + hR + hB + hF - 4f * heightField[i];
                float h = heightField[i] - meanDepth * dt * divergence + laplacian * 0.065f;
                h *= 0.9985f;

                float nx = x / (float)columns;
                float nz = z / (float)rows;
                float landing = Mathf.Exp(-55f * ((nx - 0.44f) * (nx - 0.44f) + (nz - 0.78f) * (nz - 0.78f)));
                h += landing * 0.08f * dt;
                v -= landing * 0.42f * dt;

                nextHeight[i] = Mathf.Clamp(h, -0.08f, 0.10f);
                nextVelocityX[i] = Mathf.Clamp(u, -2.2f, 2.2f);
                nextVelocityZ[i] = Mathf.Clamp(v, -2.8f, 1.2f);
            }
        }

        Swap(ref heightField, ref nextHeight);
        Swap(ref velocityX, ref nextVelocityX);
        Swap(ref velocityZ, ref nextVelocityZ);
    }

    private void UpdateNeuralVelocityField(float sceneTime)
    {
        if (trajectoryFlowNet == null)
            return;
        const int neuralFrame = 0;
        if (lastNeuralFrame == neuralFrame)
            return;
        lastNeuralFrame = neuralFrame;
        for (int z = 0; z <= rows; z++)
        {
            float nz = z / (float)rows;
            for (int x = 0; x <= columns; x++)
            {
                int i = z * Stride + x;
                if (!fluid[i])
                    continue;
                float nx = x / (float)columns;
                trajectoryFlowNet.SampleNearest(nx, nz, neuralFrame, out Vector2 flowVelocity,
                    out Vector2 trajectoryVelocity);
                Vector2 neuralVelocity = flowVelocity * flowNetworkGain + trajectoryVelocity * trajectoryNetworkGain;
                neuralVelocityX[i] = neuralVelocity.x;
                neuralVelocityZ[i] = neuralVelocity.y;
                Vector2 visibleFlow = new Vector2(neuralVelocity.x * 0.7f,
                    -1f + neuralVelocity.y * 0.45f).normalized;
                float visibleSpeed = Mathf.Clamp01(0.35f + neuralVelocity.magnitude * 0.65f);
                flowColors[i] = new Color(visibleFlow.x * 0.5f + 0.5f,
                    visibleSpeed, visibleFlow.y * 0.5f + 0.5f, 1f);
                maxNeuralSpeed = Mathf.Max(maxNeuralSpeed, neuralVelocity.magnitude);
            }
        }
        if (mesh != null)
            mesh.colors = flowColors;
    }

    private void UpdateMesh()
    {
        float dx = width / columns;
        float dz = length / rows;
        for (int z = 0; z <= rows; z++)
        {
            for (int x = 0; x <= columns; x++)
            {
                int i = z * Stride + x;
                if (!fluid[i]) continue;
                float nx = x / (float)columns;
                float nz = z / (float)rows;
                vertices[i].y = heightField[i] * heightScale;
                int left = z * Stride + Mathf.Max(0, x - 1);
                int right = z * Stride + Mathf.Min(columns, x + 1);
                int back = Mathf.Max(0, z - 1) * Stride + x;
                int forward = Mathf.Min(rows, z + 1) * Stride + x;
                float dhdx = (heightField[right] - heightField[left]) / (2f * dx);
                float dhdz = (heightField[forward] - heightField[back]) / (2f * dz);
                normals[i] = new Vector3(-dhdx * heightScale, 1f, -dhdz * heightScale).normalized;
            }
        }
        mesh.vertices = vertices;
        mesh.normals = normals;
        mesh.RecalculateBounds();
    }

    private static void Swap(ref float[] a, ref float[] b)
    {
        float[] temporary = a;
        a = b;
        b = temporary;
    }

    private void LogSimulationRange()
    {
        float minHeight = float.PositiveInfinity;
        float maxHeight = float.NegativeInfinity;
        float maxSpeed = 0f;
        for (int i = 0; i < heightField.Length; i++)
        {
            if (!fluid[i]) continue;
            minHeight = Mathf.Min(minHeight, heightField[i]);
            maxHeight = Mathf.Max(maxHeight, heightField[i]);
            maxSpeed = Mathf.Max(maxSpeed, new Vector2(velocityX[i], velocityZ[i]).magnitude);
        }
        Debug.Log($"JST shallow-water solver active: h=[{minHeight:F4}, {maxHeight:F4}], " +
                  $"max|u|={maxSpeed:F3}, TrajectoryFlowNet max forcing={maxNeuralSpeed:F3}");
    }
}
