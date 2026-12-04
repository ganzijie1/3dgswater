using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEditor;
using UnityEngine;

public static class JstMultiviewCapturePlanner
{
    private const string CollisionPrefabPath = "Assets/JST/Collision/JST2_StaticCollision_Candidate.prefab";
    private const string RequestPath = "Temp/JstMultiviewPlan.request";

    [Serializable]
    private sealed class MatrixRecord
    {
        public float[] unity_c2w;
        public float[] nerfstudio_c2w;
        public float[] opencv_c2w;
    }

    [Serializable]
    private sealed class IntrinsicsRecord
    {
        public int width;
        public int height;
        public float vertical_fov_degrees;
        public float fx;
        public float fy;
        public float cx;
        public float cy;
        public string camera_model;
    }

    [Serializable]
    private sealed class FrameRecord
    {
        public string frame_id;
        public string split;
        public int station_id;
        public int component_id;
        public float[] position_unity;
        public float yaw_degrees;
        public float pitch_degrees;
        public MatrixRecord transforms;
        public string rgb_path;
        public string depth_path;
        public string static_mask_path;
        public string dynamic_mask_path;
    }

    [Serializable]
    private sealed class StationRecord
    {
        public int station_id;
        public int component_id;
        public float[] ground_position_unity;
        public float[] camera_position_unity;
        public float[] surface_normal_unity;
        public int grid_x;
        public int grid_z;
    }

    [Serializable]
    private sealed class SourceRecord
    {
        public string collision_asset;
        public string collision_sha256;
        public string collision_role;
        public string visual_source_status;
        public string visual_source_requirement;
    }

    [Serializable]
    private sealed class PlanRecord
    {
        public string schema;
        public string generated_utc;
        public string coordinate_system;
        public string status;
        public string status_reason;
        public SourceRecord source;
        public IntrinsicsRecord intrinsics;
        public float grid_spacing_world;
        public float station_spacing_world;
        public float camera_height_world;
        public float max_walkable_slope_degrees;
        public float max_neighbor_height_delta_world;
        public int candidate_surface_count;
        public int retained_component_count;
        public int station_count;
        public int frame_count;
        public StationRecord[] stations;
        public FrameRecord[] frames;
    }

    private sealed class SurfaceNode
    {
        public int gridX;
        public int gridZ;
        public int gridY;
        public Vector3 position;
        public Vector3 normal;
        public int component = -1;
        public readonly List<int> neighbors = new List<int>();
    }

    private readonly struct GridKey : IEquatable<GridKey>
    {
        public readonly int x;
        public readonly int z;
        public readonly int y;

        public GridKey(int xValue, int zValue, int yValue)
        {
            x = xValue;
            z = zValue;
            y = yValue;
        }

        public bool Equals(GridKey other) => x == other.x && z == other.z && y == other.y;
        public override bool Equals(object obj) => obj is GridKey other && Equals(other);
        public override int GetHashCode()
        {
            unchecked
            {
                int hash = x;
                hash = (hash * 397) ^ z;
                hash = (hash * 397) ^ y;
                return hash;
            }
        }
    }

    [InitializeOnLoadMethod]
    private static void ProcessRequestAfterReload()
    {
        if (AssetDatabase.IsAssetImportWorkerProcess() || !File.Exists(RequestPath))
            return;
        File.Delete(RequestPath);
        EditorApplication.delayCall += BuildPlan;
    }

    [MenuItem("JST/Reconstruction/Build Calibrated Capture Plan")]
    public static void BuildPlan()
    {
        try
        {
            GameObject prefab = AssetDatabase.LoadAssetAtPath<GameObject>(CollisionPrefabPath);
            if (prefab == null)
                throw new InvalidOperationException("Missing collision candidate prefab: " + CollisionPrefabPath);

            MeshCollider sourceCollider = prefab.GetComponentInChildren<MeshCollider>(true);
            if (sourceCollider == null || sourceCollider.sharedMesh == null)
                throw new InvalidOperationException("Collision candidate has no readable MeshCollider mesh");

            Mesh mesh = sourceCollider.sharedMesh;
            Bounds bounds = mesh.bounds;
            float horizontalExtent = Mathf.Max(bounds.size.x, bounds.size.z);
            float gridSpacing = Mathf.Clamp(horizontalExtent / 56f, 0.35f, 0.8f);
            float verticalLayerSpacing = gridSpacing * 0.5f;
            float cameraHeight = Mathf.Clamp(bounds.size.y * 0.09f, 1.35f, 1.8f);
            const float maxSlope = 48f;
            float maxHeightDelta = gridSpacing * Mathf.Tan(maxSlope * Mathf.Deg2Rad);

            List<SurfaceNode> nodes = SampleWalkableSurface(mesh, gridSpacing, verticalLayerSpacing, maxSlope);
            BuildConnectivity(nodes, maxHeightDelta);
            int retainedComponents = LabelAndFilterComponents(nodes, 12);
            List<SurfaceNode> retained = nodes.FindAll(node => node.component >= 0);
            retained.Sort((left, right) =>
            {
                int componentOrder = left.component.CompareTo(right.component);
                if (componentOrder != 0) return componentOrder;
                int zOrder = left.gridZ.CompareTo(right.gridZ);
                if (zOrder != 0) return zOrder;
                return ((left.gridZ & 1) == 0 ? left.gridX.CompareTo(right.gridX) : right.gridX.CompareTo(left.gridX));
            });

            float stationSpacing = Mathf.Max(0.8f, gridSpacing * 1.75f);
            var acceptedPositions = new Dictionary<(int, int, int), List<Vector3>>();
            var stations = new List<StationRecord>();
            for (int index = 0; index < retained.Count; index++)
            {
                SurfaceNode node = retained[index];
                int bucketX = Mathf.FloorToInt(node.position.x / stationSpacing);
                int bucketZ = Mathf.FloorToInt(node.position.z / stationSpacing);
                bool tooClose = false;
                for (int x = bucketX - 1; x <= bucketX + 1 && !tooClose; x++)
                for (int z = bucketZ - 1; z <= bucketZ + 1 && !tooClose; z++)
                {
                    if (!acceptedPositions.TryGetValue((node.component, x, z), out List<Vector3> accepted))
                        continue;
                    foreach (Vector3 acceptedPosition in accepted)
                    {
                        if (Vector3.Distance(acceptedPosition, node.position) < stationSpacing)
                        {
                            tooClose = true;
                            break;
                        }
                    }
                }
                if (tooClose)
                    continue;
                var bucketKey = (node.component, bucketX, bucketZ);
                if (!acceptedPositions.TryGetValue(bucketKey, out List<Vector3> bucket))
                {
                    bucket = new List<Vector3>();
                    acceptedPositions.Add(bucketKey, bucket);
                }
                bucket.Add(node.position);
                Vector3 cameraPosition = node.position + Vector3.up * cameraHeight;
                stations.Add(new StationRecord
                {
                    station_id = stations.Count,
                    component_id = node.component,
                    ground_position_unity = Vector(node.position),
                    camera_position_unity = Vector(cameraPosition),
                    surface_normal_unity = Vector(node.normal),
                    grid_x = node.gridX,
                    grid_z = node.gridZ
                });
            }

            const int width = 1280;
            const int height = 720;
            const float verticalFov = 60f;
            float fy = height / (2f * Mathf.Tan(verticalFov * 0.5f * Mathf.Deg2Rad));
            float fx = fy;
            var frames = new List<FrameRecord>(stations.Count * 4);
            float[] yawAngles = { 0f, 90f, 180f, 270f };
            foreach (StationRecord station in stations)
            {
                Vector3 cameraPosition = new Vector3(
                    station.camera_position_unity[0],
                    station.camera_position_unity[1],
                    station.camera_position_unity[2]);
                string split = station.station_id % 10 == 0 ? "eval" : "train";
                foreach (float yaw in yawAngles)
                {
                    Quaternion rotation = Quaternion.Euler(0f, yaw, 0f);
                    Matrix4x4 unityC2W = Matrix4x4.TRS(cameraPosition, rotation, Vector3.one);
                    string frameId = string.Format(CultureInfo.InvariantCulture, "s{0:D5}_y{1:D3}", station.station_id, Mathf.RoundToInt(yaw));
                    frames.Add(new FrameRecord
                    {
                        frame_id = frameId,
                        split = split,
                        station_id = station.station_id,
                        component_id = station.component_id,
                        position_unity = Vector(cameraPosition),
                        yaw_degrees = yaw,
                        pitch_degrees = 0f,
                        transforms = new MatrixRecord
                        {
                            unity_c2w = Matrix(unityC2W),
                            nerfstudio_c2w = Matrix(unityC2W * Matrix4x4.Scale(new Vector3(1f, 1f, -1f))),
                            opencv_c2w = Matrix(unityC2W * Matrix4x4.Scale(new Vector3(1f, -1f, 1f)))
                        },
                        rgb_path = "images/" + frameId + ".png",
                        depth_path = "depth/" + frameId + ".exr",
                        static_mask_path = "masks_static/" + frameId + ".png",
                        dynamic_mask_path = "masks_dynamic/" + frameId + ".png"
                    });
                }
            }

            string projectRoot = Directory.GetParent(Application.dataPath).FullName;
            string workspaceRoot = Directory.GetParent(projectRoot).FullName;
            string outputRoot = Path.Combine(workspaceRoot, "JST-Multiview-Dataset");
            Directory.CreateDirectory(outputRoot);
            var plan = new PlanRecord
            {
                schema = "jst.multiview.capture-plan.v1",
                generated_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                coordinate_system = "Unity left-handed, +X right, +Y up, +Z forward; matrices are row-major arrays",
                status = "planned_not_captured",
                status_reason = "Collision-derived route only. RGB frames require an approved translation-consistent visual source.",
                source = new SourceRecord
                {
                    collision_asset = CollisionPrefabPath,
                    collision_sha256 = "8ebe769316cc57fc85391a4ca6cb521fa82a9fff8c1d5423f8b5ca6f88aa1044",
                    collision_role = "candidate navigation/collision proxy only; never a visual training target",
                    visual_source_status = "missing",
                    visual_source_requirement = "HY-World 2.0 WorldStereo or equivalent camera-conditioned multi-view generation with non-zero translation"
                },
                intrinsics = new IntrinsicsRecord
                {
                    width = width,
                    height = height,
                    vertical_fov_degrees = verticalFov,
                    fx = fx,
                    fy = fy,
                    cx = width * 0.5f,
                    cy = height * 0.5f,
                    camera_model = "PINHOLE"
                },
                grid_spacing_world = gridSpacing,
                station_spacing_world = stationSpacing,
                camera_height_world = cameraHeight,
                max_walkable_slope_degrees = maxSlope,
                max_neighbor_height_delta_world = maxHeightDelta,
                candidate_surface_count = nodes.Count,
                retained_component_count = retainedComponents,
                station_count = stations.Count,
                frame_count = frames.Count,
                stations = stations.ToArray(),
                frames = frames.ToArray()
            };

            string planPath = Path.Combine(outputRoot, "capture_plan.json");
            File.WriteAllText(planPath, JsonUtility.ToJson(plan, true));
            File.WriteAllText(Path.Combine(outputRoot, "STATUS.txt"),
                "PLANNED_NOT_CAPTURED\n" +
                "The route and fixed camera calibration are ready.\n" +
                "Do not train from the legacy panorama-only SPZ.\n" +
                "RGB/depth/masks must come from a translation-consistent visual source.\n");
            Debug.Log(string.Format(CultureInfo.InvariantCulture,
                "JST_MULTIVIEW_PLAN_READY path={0} nodes={1} components={2} stations={3} frames={4} spacing={5:F4} height={6:F4}",
                planPath, nodes.Count, retainedComponents, stations.Count, frames.Count, gridSpacing, cameraHeight));
        }
        catch (Exception exception)
        {
            Debug.LogException(exception);
        }
    }

    private static List<SurfaceNode> SampleWalkableSurface(Mesh mesh, float spacing, float layerSpacing, float maxSlope)
    {
        Vector3[] vertices = mesh.vertices;
        int[] triangles = mesh.triangles;
        float minimumUp = Mathf.Cos(maxSlope * Mathf.Deg2Rad);
        var sampled = new Dictionary<GridKey, SurfaceNode>();
        for (int triangle = 0; triangle < triangles.Length; triangle += 3)
        {
            Vector3 a = vertices[triangles[triangle]];
            Vector3 b = vertices[triangles[triangle + 1]];
            Vector3 c = vertices[triangles[triangle + 2]];
            Vector3 cross = Vector3.Cross(b - a, c - a);
            float doubleArea = cross.magnitude;
            if (doubleArea < 1e-6f)
                continue;
            Vector3 normal = cross / doubleArea;
            if (normal.y < minimumUp)
                continue;

            float longestEdge = Mathf.Max(Vector3.Distance(a, b), Mathf.Max(Vector3.Distance(b, c), Vector3.Distance(c, a)));
            int subdivisions = Mathf.Clamp(Mathf.CeilToInt(longestEdge / spacing), 1, 24);
            for (int row = 0; row <= subdivisions; row++)
            {
                for (int column = 0; column <= subdivisions - row; column++)
                {
                    float u = row / (float)subdivisions;
                    float v = column / (float)subdivisions;
                    float w = 1f - u - v;
                    Vector3 point = a * w + b * u + c * v;
                    int gx = Mathf.RoundToInt(point.x / spacing);
                    int gz = Mathf.RoundToInt(point.z / spacing);
                    int gy = Mathf.RoundToInt(point.y / layerSpacing);
                    var key = new GridKey(gx, gz, gy);
                    if (!sampled.TryGetValue(key, out SurfaceNode existing) || point.y > existing.position.y)
                    {
                        sampled[key] = new SurfaceNode
                        {
                            gridX = gx,
                            gridZ = gz,
                            gridY = gy,
                            position = point,
                            normal = normal
                        };
                    }
                }
            }
        }
        return new List<SurfaceNode>(sampled.Values);
    }

    private static void BuildConnectivity(List<SurfaceNode> nodes, float maxHeightDelta)
    {
        var byXZ = new Dictionary<(int, int), List<int>>();
        for (int index = 0; index < nodes.Count; index++)
        {
            var key = (nodes[index].gridX, nodes[index].gridZ);
            if (!byXZ.TryGetValue(key, out List<int> indices))
            {
                indices = new List<int>();
                byXZ.Add(key, indices);
            }
            indices.Add(index);
        }

        int[,] offsets = { { 1, 0 }, { -1, 0 }, { 0, 1 }, { 0, -1 } };
        for (int index = 0; index < nodes.Count; index++)
        {
            SurfaceNode node = nodes[index];
            for (int offset = 0; offset < offsets.GetLength(0); offset++)
            {
                var neighborKey = (node.gridX + offsets[offset, 0], node.gridZ + offsets[offset, 1]);
                if (!byXZ.TryGetValue(neighborKey, out List<int> candidates))
                    continue;
                foreach (int candidateIndex in candidates)
                {
                    if (Mathf.Abs(nodes[candidateIndex].position.y - node.position.y) <= maxHeightDelta)
                        node.neighbors.Add(candidateIndex);
                }
            }
        }
    }

    private static int LabelAndFilterComponents(List<SurfaceNode> nodes, int minimumSize)
    {
        var components = new List<List<int>>();
        var visited = new bool[nodes.Count];
        for (int start = 0; start < nodes.Count; start++)
        {
            if (visited[start])
                continue;
            var members = new List<int>();
            var queue = new Queue<int>();
            queue.Enqueue(start);
            visited[start] = true;
            while (queue.Count > 0)
            {
                int current = queue.Dequeue();
                members.Add(current);
                foreach (int neighbor in nodes[current].neighbors)
                {
                    if (visited[neighbor])
                        continue;
                    visited[neighbor] = true;
                    queue.Enqueue(neighbor);
                }
            }
            if (members.Count >= minimumSize)
                components.Add(members);
        }

        components.Sort((left, right) => right.Count.CompareTo(left.Count));
        for (int component = 0; component < components.Count; component++)
        {
            foreach (int index in components[component])
                nodes[index].component = component;
        }
        return components.Count;
    }

    private static float[] Vector(Vector3 value) => new[] { value.x, value.y, value.z };

    private static float[] Matrix(Matrix4x4 value)
    {
        var output = new float[16];
        for (int row = 0; row < 4; row++)
        for (int column = 0; column < 4; column++)
            output[row * 4 + column] = value[row, column];
        return output;
    }
}
