using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using Gsplat;
using UnityEngine;
using UnityEngine.SceneManagement;

#if UNITY_EDITOR
using UnityEditor;
#endif

/// <summary>
/// Play-mode-only calibrated RGB capture for an approved translated source SPZ.
/// The component is created from a Temp request and never modifies the saved scene.
/// Dynamic water is deliberately excluded; semantic masks are generated separately.
/// </summary>
public sealed class JstMultiviewRgbCapture : MonoBehaviour
{
    const string RequestRelativePath = "Temp/JstMultiviewCapture.request.json";

    [Serializable]
    sealed class CaptureRequest
    {
        public string plan_path;
        public int max_frames;
    }

    [Serializable]
    sealed class PlanSource
    {
        public string visual_source;
        public string visual_source_sha256;
        public string visual_source_status;
        public float[] spz_unity_root_transform;
    }

    [Serializable]
    sealed class PlanIntrinsics
    {
        public int width;
        public int height;
        public float vertical_fov_degrees;
        public float fx;
        public float fy;
        public float cx;
        public float cy;
    }

    [Serializable]
    sealed class FrameTransforms
    {
        public float[] unity_c2w;
    }

    [Serializable]
    sealed class PlanFrame
    {
        public string frame_id;
        public string split;
        public int station_id;
        public FrameTransforms transforms;
        public string rgb_path;
    }

    [Serializable]
    sealed class CapturePlan
    {
        public string schema;
        public string status;
        public PlanSource source;
        public PlanIntrinsics intrinsics;
        public PlanFrame[] frames;
    }

    [Serializable]
    sealed class CapturedFrame
    {
        public string frame_id;
        public string split;
        public int station_id;
        public string rgb_path;
        public string sha256;
        public int width;
        public int height;
    }

    [Serializable]
    sealed class CaptureManifest
    {
        public string schema;
        public string created_utc;
        public string status;
        public string plan_path;
        public string plan_sha256;
        public string visual_source;
        public string visual_source_sha256;
        public int requested_frame_count;
        public int captured_frame_count;
        public string dynamic_content_policy;
        public string mask_status;
        public CapturedFrame[] frames;
    }

    CaptureRequest request;
    CapturePlan plan;
    string planPath;
    string datasetRoot;
    GameObject splatObject;
    GsplatAsset runtimeAsset;
    Camera captureCamera;
    RenderTexture target;
    Texture2D readback;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void StartRequestedCapture()
    {
        string projectRoot = Directory.GetParent(Application.dataPath).FullName;
        string requestPath = Path.Combine(projectRoot, RequestRelativePath);
        if (!File.Exists(requestPath))
            return;

        var host = new GameObject("JST Calibrated RGB Capture (runtime only)");
        DontDestroyOnLoad(host);
        host.AddComponent<JstMultiviewRgbCapture>();
    }

    IEnumerator Start()
    {
        Exception failure = null;
        IEnumerator capture = CaptureRoutine();
        while (true)
        {
            bool moved = false;
            object current = null;
            try
            {
                moved = capture.MoveNext();
                if (moved)
                    current = capture.Current;
            }
            catch (Exception exception)
            {
                failure = exception;
            }
            if (failure != null || !moved)
                break;
            yield return current;
        }
        if (failure != null)
            Debug.LogException(failure);
        Cleanup();
#if UNITY_EDITOR
        EditorApplication.isPlaying = false;
#else
        Application.Quit();
#endif
    }

    IEnumerator CaptureRoutine()
    {
        string projectRoot = Directory.GetParent(Application.dataPath).FullName;
        string requestPath = Path.Combine(projectRoot, RequestRelativePath);
        request = JsonUtility.FromJson<CaptureRequest>(File.ReadAllText(requestPath));
        File.Delete(requestPath);
        if (request == null || string.IsNullOrWhiteSpace(request.plan_path))
            throw new InvalidDataException("Capture request has no plan_path");

        planPath = Path.GetFullPath(request.plan_path);
        datasetRoot = Path.GetDirectoryName(planPath);
        plan = JsonUtility.FromJson<CapturePlan>(File.ReadAllText(planPath));
        ValidatePlan();
        DisableSavedSceneRoots();
        CreateSourceRenderer();
        CreateCamera();

        var renderer = splatObject.GetComponent<GsplatRenderer>();
        float deadline = Time.realtimeSinceStartup + 120f;
        while (!renderer.Valid)
        {
            if (Time.realtimeSinceStartup > deadline)
                throw new TimeoutException("Source SPZ did not become renderable within 120 seconds");
            yield return null;
        }

        int limit = request.max_frames > 0
            ? Mathf.Min(request.max_frames, plan.frames.Length)
            : plan.frames.Length;
        var captured = new List<CapturedFrame>(limit);
        for (int index = 0; index < limit; index++)
        {
            PlanFrame frame = plan.frames[index];
            ApplyCameraPose(frame.transforms.unity_c2w);

            // One frame updates view-dependent splat sorting; the next is captured.
            yield return new WaitForEndOfFrame();
            yield return new WaitForEndOfFrame();

            string output = Path.GetFullPath(Path.Combine(datasetRoot, frame.rgb_path));
            Directory.CreateDirectory(Path.GetDirectoryName(output));
            RenderTexture previous = RenderTexture.active;
            RenderTexture.active = target;
            readback.ReadPixels(new Rect(0, 0, target.width, target.height), 0, 0, false);
            readback.Apply(false, false);
            RenderTexture.active = previous;
            File.WriteAllBytes(output, readback.EncodeToPNG());
            captured.Add(new CapturedFrame
            {
                frame_id = frame.frame_id,
                split = frame.split,
                station_id = frame.station_id,
                rgb_path = frame.rgb_path.Replace('\\', '/'),
                sha256 = Sha256(output),
                width = target.width,
                height = target.height
            });
            if ((index + 1) % 25 == 0 || index + 1 == limit)
                Debug.Log($"JST_RGB_CAPTURE_PROGRESS {index + 1}/{limit}");
        }

        var manifest = new CaptureManifest
        {
            schema = "jst.multiview.rgb-capture.v1",
            created_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
            status = limit == plan.frames.Length ? "rgb_captured_masks_pending" : "rgb_smoke_capture_masks_pending",
            plan_path = planPath,
            plan_sha256 = Sha256(planPath),
            visual_source = plan.source.visual_source,
            visual_source_sha256 = plan.source.visual_source_sha256,
            requested_frame_count = limit,
            captured_frame_count = captured.Count,
            dynamic_content_policy = "All saved-scene roots disabled; source SPZ only. Water masks pending and training remains disabled.",
            mask_status = "pending_semantic_water_segmentation",
            frames = captured.ToArray()
        };
        string manifestPath = Path.Combine(datasetRoot,
            limit == plan.frames.Length ? "rgb_capture_manifest.json" : "rgb_smoke_capture_manifest.json");
        File.WriteAllText(manifestPath, JsonUtility.ToJson(manifest, true));
        Debug.Log($"JST_RGB_CAPTURE_COMPLETE path={manifestPath} frames={captured.Count}");
    }

    void ValidatePlan()
    {
        if (plan == null || plan.schema != "jst.multiview.capture-plan.v1")
            throw new InvalidDataException("Unexpected or missing capture plan schema");
        if (plan.source == null || plan.source.visual_source_status != "approved_translation_consistent")
            throw new InvalidDataException("Capture plan visual source is not approved_translation_consistent");
        if (string.IsNullOrWhiteSpace(plan.source.visual_source) || !File.Exists(plan.source.visual_source))
            throw new FileNotFoundException("Approved visual source SPZ is missing", plan.source.visual_source);
        if (!string.Equals(Sha256(plan.source.visual_source), plan.source.visual_source_sha256,
                StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Visual source SPZ hash differs from the capture plan");
        if (plan.source.spz_unity_root_transform == null || plan.source.spz_unity_root_transform.Length != 16)
            throw new InvalidDataException("Capture plan has no valid SPZ root transform");
        if (plan.intrinsics == null || plan.intrinsics.width <= 0 || plan.intrinsics.height <= 0)
            throw new InvalidDataException("Capture plan intrinsics are invalid");
        if (plan.frames == null || plan.frames.Length == 0)
            throw new InvalidDataException("Capture plan has no frames");
    }

    void DisableSavedSceneRoots()
    {
        Scene scene = SceneManager.GetActiveScene();
        foreach (GameObject root in scene.GetRootGameObjects())
        {
            if (root != gameObject)
                root.SetActive(false);
        }
    }

    void CreateSourceRenderer()
    {
        runtimeAsset = GsplatRuntimeLoader.LoadFile(plan.source.visual_source, CompressionMode.Spark);
        splatObject = new GameObject("Approved Hy-World source SPZ");
        DontDestroyOnLoad(splatObject);
        ApplyTransform(splatObject.transform, plan.source.spz_unity_root_transform);
        GsplatRenderer renderer = splatObject.AddComponent<GsplatRenderer>();
        renderer.AsyncUpload = false;
        renderer.RenderBeforeUploadComplete = false;
        renderer.SplatDownscaleFactor = 0f;
        renderer.GsplatAsset = runtimeAsset;
    }

    void CreateCamera()
    {
        var cameraObject = new GameObject("Calibrated capture camera");
        DontDestroyOnLoad(cameraObject);
        captureCamera = cameraObject.AddComponent<Camera>();
        captureCamera.fieldOfView = plan.intrinsics.vertical_fov_degrees;
        captureCamera.aspect = plan.intrinsics.width / (float)plan.intrinsics.height;
        captureCamera.nearClipPlane = 0.03f;
        captureCamera.farClipPlane = 1000f;
        captureCamera.clearFlags = CameraClearFlags.SolidColor;
        captureCamera.backgroundColor = new Color(0.18f, 0.23f, 0.30f, 1f);
        captureCamera.allowHDR = false;
        captureCamera.allowMSAA = false;
        target = new RenderTexture(
            plan.intrinsics.width,
            plan.intrinsics.height,
            24,
            RenderTextureFormat.ARGB32,
            RenderTextureReadWrite.sRGB);
        target.name = "JST Calibrated RGB Target";
        target.Create();
        captureCamera.targetTexture = target;
        readback = new Texture2D(target.width, target.height, TextureFormat.RGB24, false, false);
    }

    void ApplyCameraPose(float[] values)
    {
        if (values == null || values.Length != 16)
            throw new InvalidDataException("Frame has no valid unity_c2w matrix");
        Matrix4x4 matrix = Matrix(values);
        captureCamera.transform.SetPositionAndRotation(matrix.GetColumn(3), matrix.rotation);
    }

    static void ApplyTransform(Transform targetTransform, float[] values)
    {
        Matrix4x4 matrix = Matrix(values);
        Vector3 scale = new Vector3(
            matrix.GetColumn(0).magnitude,
            matrix.GetColumn(1).magnitude,
            matrix.GetColumn(2).magnitude);
        if (scale.x <= 0f || scale.y <= 0f || scale.z <= 0f)
            throw new InvalidDataException("SPZ root transform has an invalid scale");
        targetTransform.SetPositionAndRotation(matrix.GetColumn(3), matrix.rotation);
        targetTransform.localScale = scale;
    }

    static Matrix4x4 Matrix(float[] values)
    {
        var matrix = new Matrix4x4();
        for (int row = 0; row < 4; row++)
        for (int column = 0; column < 4; column++)
            matrix[row, column] = values[row * 4 + column];
        return matrix;
    }

    static string Sha256(string path)
    {
        using SHA256 digest = SHA256.Create();
        using FileStream stream = File.OpenRead(path);
        return BitConverter.ToString(digest.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
    }

    void Cleanup()
    {
        if (captureCamera)
            captureCamera.targetTexture = null;
        if (target)
        {
            target.Release();
            Destroy(target);
        }
        if (readback)
            Destroy(readback);
        if (splatObject)
            Destroy(splatObject);
        if (captureCamera)
            Destroy(captureCamera.gameObject);
        if (runtimeAsset)
            Destroy(runtimeAsset);
    }
}
