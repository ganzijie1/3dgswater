using UnityEngine;
using UnityEngine.Rendering;

public sealed class JstWaterfall : MonoBehaviour
{
    [SerializeField, Range(16, 96)] private int columns = 48;
    [SerializeField, Range(24, 128)] private int rows = 80;
    [SerializeField] private float width = 3.7f;
    [SerializeField] private float fallHeight = 5.4f;
    [SerializeField] private float initialSpeed = 1.4f;
    [SerializeField] private float gravity = 5.8f;

    private Mesh mesh;
    private Vector3[] vertices;
    private Vector3[] baseVertices;
    private TrajectoryFlowNetField trajectoryFlowNet;
    private float[] neuralLateral;
    private float[] neuralPhase;
    private Color[] flowColors;
    private int lastNeuralFrame = -1;

    private void OnEnable()
    {
        lastNeuralFrame = -1;
        trajectoryFlowNet = TrajectoryFlowNetField.Load();
        BuildSheet();
    }

    private void Update()
    {
        if (mesh == null || !Application.isPlaying)
            return;

        float time = Time.time;
        int stride = columns + 1;
        for (int y = 0; y <= rows; y++)
        {
            float tau = y / (float)rows;
            float velocity = Mathf.Sqrt(initialSpeed * initialSpeed + 2f * gravity * fallHeight * tau);
            for (int x = 0; x <= columns; x++)
            {
                int i = y * stride + x;
                Vector3 p = baseVertices[i];
                float across = x / (float)columns;
                float sourceTau = Mathf.Repeat(tau - time * velocity / fallHeight * 0.08f, 1f);
                float lateral = 0f;
                float depth = 0f;
                if (trajectoryFlowNet != null)
                {
                    trajectoryFlowNet.Sample(across, 1f - sourceTau, 0.1f,
                        out Vector2 flowVelocity, out Vector2 trajectoryVelocity);
                    lateral = flowVelocity.x * 0.018f + trajectoryVelocity.x * 0.008f;
                    depth = flowVelocity.y * 0.032f + trajectoryVelocity.y * 0.014f;
                }
                vertices[i].x = p.x + lateral * (0.35f + tau);
                vertices[i].y = p.y;
                vertices[i].z = p.z + depth * (0.5f + tau);
            }
        }
        mesh.vertices = vertices;
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();
    }

    private void BuildSheet()
    {
        int stride = columns + 1;
        vertices = new Vector3[stride * (rows + 1)];
        baseVertices = new Vector3[vertices.Length];
        neuralLateral = new float[vertices.Length];
        neuralPhase = new float[vertices.Length];
        flowColors = new Color[vertices.Length];
        var uv = new Vector2[vertices.Length];
        var triangles = new int[columns * rows * 6];

        for (int y = 0; y <= rows; y++)
        {
            float tau = y / (float)rows;
            float contraction = Mathf.Lerp(1f, 0.78f, tau);
            for (int x = 0; x <= columns; x++)
            {
                float across = x / (float)columns;
                int i = y * stride + x;
                float px = (across - 0.5f) * width * contraction;
                float py = -tau * fallHeight;
                float pz = 0.14f * tau * tau;
                baseVertices[i] = vertices[i] = new Vector3(px, py, pz);
                uv[i] = new Vector2(across, tau);
                flowColors[i] = new Color(0.5f, 0.75f, 1f, 1f);
            }
        }

        int ti = 0;
        for (int y = 0; y < rows; y++)
        {
            for (int x = 0; x < columns; x++)
            {
                int i = y * stride + x;
                triangles[ti++] = i;
                triangles[ti++] = i + stride;
                triangles[ti++] = i + 1;
                triangles[ti++] = i + 1;
                triangles[ti++] = i + stride;
                triangles[ti++] = i + stride + 1;
            }
        }

        mesh = new Mesh { name = "JST Gravity Waterfall Sheet", indexFormat = IndexFormat.UInt32 };
        mesh.MarkDynamic();
        mesh.vertices = vertices;
        mesh.uv = uv;
        mesh.colors = flowColors;
        mesh.triangles = triangles;
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();

        MeshFilter filter = GetComponent<MeshFilter>();
        if (filter == null) filter = gameObject.AddComponent<MeshFilter>();
        filter.sharedMesh = mesh;
        MeshRenderer meshRenderer = GetComponent<MeshRenderer>();
        if (meshRenderer == null) meshRenderer = gameObject.AddComponent<MeshRenderer>();
        meshRenderer.sharedMaterial = JstWaterMaterial.Create(true);
        meshRenderer.shadowCastingMode = ShadowCastingMode.Off;
        meshRenderer.receiveShadows = false;
    }

    private void UpdateNeuralCache(float sceneTime)
    {
        if (trajectoryFlowNet == null || neuralLateral == null)
            return;
        int neuralFrame = trajectoryFlowNet.GetFrame(sceneTime);
        if (neuralFrame == lastNeuralFrame)
            return;
        lastNeuralFrame = neuralFrame;
        int stride = columns + 1;
        for (int y = 0; y <= rows; y++)
        {
            float tau = y / (float)rows;
            for (int x = 0; x <= columns; x++)
            {
                int i = y * stride + x;
                float across = x / (float)columns;
                trajectoryFlowNet.SampleNearest(across, 1f - tau, neuralFrame, out Vector2 flowVelocity,
                    out Vector2 trajectoryVelocity);
                neuralLateral[i] = flowVelocity.x * 0.028f + trajectoryVelocity.x * 0.012f;
                neuralPhase[i] = (flowVelocity.y + trajectoryVelocity.y * 0.35f) * 0.8f;
                Vector2 visibleFlow = new Vector2(
                    flowVelocity.x * 0.22f + trajectoryVelocity.x * 0.08f,
                    1f + flowVelocity.y * 0.10f).normalized;
                float visibleSpeed = Mathf.Clamp01(0.55f + flowVelocity.magnitude * 0.35f);
                flowColors[i] = new Color(visibleFlow.x * 0.5f + 0.5f,
                    visibleSpeed, visibleFlow.y * 0.5f + 0.5f, 1f);
            }
        }
        if (mesh != null)
            mesh.colors = flowColors;
    }

}
