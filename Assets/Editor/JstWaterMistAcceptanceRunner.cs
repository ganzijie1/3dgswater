using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Gsplat;

[InitializeOnLoad]
public static class JstWaterMistAcceptanceRunner
{
    // File-triggered validation preserves this Unity editor process.
    const string MainScene = "Assets/Scenes/JSTWorld.unity";
    const string TestScene = "Assets/Scenes/JSTWaterMistTest.unity";
    const string StageKey = "JstWaterMistAcceptance.Stage";
    static readonly string ProjectRoot = Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
    static readonly string Request = Path.Combine(ProjectRoot, "Tools", "WaterMist", "run_phase_b.request");
    static readonly string PreviewRequest = Path.Combine(ProjectRoot, "Tools", "WaterMist", "open_live_preview.request");
    static readonly string GauSmokeRequest = Path.Combine(ProjectRoot, "Tools", "WaterMist", "backend_gausmoke.request");
    static readonly string PhysGasFluidRequest = Path.Combine(ProjectRoot, "Tools", "WaterMist", "backend_physgasfluid.request");
    static readonly string OffRequest = Path.Combine(ProjectRoot, "Tools", "WaterMist", "backend_off.request");
    static readonly string LiveCaptureRequest = Path.Combine(ProjectRoot, "Tools", "WaterMist", "capture_live_preview.request");
    static readonly string Output = Path.Combine(ProjectRoot, "Logs", "JstWaterMistAcceptance");
    static bool WorldPreviewActive => File.Exists(Path.Combine(ProjectRoot, "Temp", "JstCourierWorld.active"));
    static double started;
    static bool shot0, fixedB, fixedC, shot1, shot2, shot3, sourceStopped;
    static Quaternion cameraStart;
    static float massAtStop;
    static float lastDecayMass;
    static bool decayMonotonic;
    static int maxMist;
    static float lateVelocityChangeMax;
    static float lateDensityChangeMax;
    static double nextRequestPoll;
    static int liveCaptureStage;
    static string motionFolder;
    static double motionStart, nextFrame;
    static int motionIndex;
    static double liveCaptureStarted;

    [Serializable]
    sealed class Report
    {
        public bool passed;
        public bool fallback;
        public string fallback_reason;
        public long solver_steps;
        public int maximum_visible_mist_cells;
        public float density_mass_before_source_stop;
        public float density_mass_after_decay;
        public bool source_off_decay;
        public bool source_off_decay_monotonic;
        public bool camera_test_completed;
        public float maximum_late_velocity_change_l2;
        public bool velocity_remained_dynamic;
        public float maximum_late_density_change_l2;
        public bool density_remained_dynamic;
        public float duration_seconds;
        public string scene;
    }

    static JstWaterMistAcceptanceRunner()
    {
        EditorApplication.delayCall += Bootstrap;
        EditorApplication.update += PollRequests;
    }

    static void PollRequests()
    {
        if (EditorApplication.timeSinceStartup < nextRequestPoll) return;
        nextRequestPoll = EditorApplication.timeSinceStartup + .5;
        if (File.Exists(GauSmokeRequest)) SwitchLiveBackend(GauSmokeRequest, JstWaterMist.MistBackend.GauSmokeCore);
        else if (File.Exists(PhysGasFluidRequest)) SwitchLiveBackend(PhysGasFluidRequest, JstWaterMist.MistBackend.PhysGasFluidCore);
        else if (File.Exists(OffRequest)) SwitchLiveBackend(OffRequest, JstWaterMist.MistBackend.Off);
        else if (File.Exists(Path.Combine(ProjectRoot,"Tools/WaterMist/record_plume.request")))
        {
            File.Delete(Path.Combine(ProjectRoot,"Tools/WaterMist/record_plume.request"));
            if (!EditorApplication.isPlaying) return;
            motionFolder = Path.Combine(Output, "motion-" + DateTime.Now.ToString("yyyyMMdd-HHmmss"));
            Directory.CreateDirectory(motionFolder);
            motionStart = nextFrame = EditorApplication.timeSinceStartup;
            motionIndex = 0;
            EditorApplication.update -= RecordPlume;
            EditorApplication.update += RecordPlume;
        }
        else if (File.Exists(LiveCaptureRequest)) StartLiveCapture();
        else if (File.Exists(Request) || File.Exists(PreviewRequest)) Bootstrap();
    }

    static void RecordPlume()
    {
        double now = EditorApplication.timeSinceStartup;
        if (!EditorApplication.isPlaying || now-motionStart >= 32)
        {
            EditorApplication.update -= RecordPlume;
            return;
        }
        if (now < nextFrame) return;
        nextFrame = now + .12;
        var crop = new Rect(400, 255, 360, 180);
        string basename = Path.Combine(motionFolder, (motionIndex++).ToString("D4"));
        Capture(basename+".png", crop);
        if (motionIndex % 8 != 1) return;
        var material = Array.Find(Resources.FindObjectsOfTypeAll<Material>(), m => m.name=="JST Eulerian Water Mist");
        if (material == null) return;
        float extinction = material.GetFloat("_Extinction");
        try { material.SetFloat("_Extinction",0); Capture(basename+"-clear.png",crop); }
        finally { material.SetFloat("_Extinction",extinction); }
    }

    static void StartLiveCapture()
    {
        File.Delete(LiveCaptureRequest);
        if (!EditorApplication.isPlaying)
        {
            Debug.LogError("JST_MIST_LIVE_CAPTURE_FAILED play_mode_required");
            return;
        }
        Directory.CreateDirectory(Output);
        var gameViewType = typeof(EditorWindow).Assembly.GetType("UnityEditor.GameView");
        if (gameViewType != null) EditorWindow.GetWindow(gameViewType).Focus();
        liveCaptureStage = 0;
        liveCaptureStarted = EditorApplication.timeSinceStartup;
        EditorApplication.update -= CaptureLiveFrames;
        EditorApplication.update += CaptureLiveFrames;
    }

    static void CaptureLiveFrames()
    {
        if (!EditorApplication.isPlaying)
        {
            EditorApplication.update -= CaptureLiveFrames;
            return;
        }
        double elapsed = EditorApplication.timeSinceStartup - liveCaptureStarted;
        if (liveCaptureStage == 0)
        {
            Capture("live-combined-a.png");
            ScreenCapture.CaptureScreenshot(Path.Combine(Output, "live-game-view.png"));
            liveCaptureStage = 1;
        }
        else if (liveCaptureStage == 1 && elapsed >= 2.0)
        {
            Capture("live-combined-b.png");
            // Render the same simulation tick with zero optical extinction.
            // This isolates the mist contribution from moving water and foam.
            var material = Array.Find(Resources.FindObjectsOfTypeAll<Material>(),
                candidate => candidate.name == "JST Eulerian Water Mist");
            if (material != null)
            {
                float extinction = material.GetFloat("_Extinction");
                try
                {
                    material.SetFloat("_Extinction", 0f);
                    Capture("live-combined-b-without-mist.png");
                }
                finally { material.SetFloat("_Extinction", extinction); }
            }
            liveCaptureStage = 2;
            EditorApplication.update -= CaptureLiveFrames;
            Debug.Log("JST_MIST_LIVE_CAPTURE_COMPLETE interval=2s");
        }
    }

    static void SwitchLiveBackend(string request, JstWaterMist.MistBackend backend)
    {
        File.Delete(request);
        var mist = UnityEngine.Object.FindFirstObjectByType<JstWaterMist>(FindObjectsInactive.Include);
        if (mist == null)
        {
            Debug.LogError("JST_MIST_BACKEND_SWITCH_FAILED component_missing");
            return;
        }
        mist.enabled = true;
        mist.SimulationEnabled = true;
        mist.GenerationEnabled = true;
        mist.Backend = backend;
        EnsureProductionWaterEnabled();
        Debug.Log("JST_MIST_BACKEND_SWITCHED " + mist.BackendLabel);
    }

    static GsplatTrajectoryFlow EnsureProductionWaterEnabled()
    {
        var waterFlow = UnityEngine.Object.FindFirstObjectByType<GsplatTrajectoryFlow>(
            FindObjectsInactive.Include);
        if (waterFlow == null)
            throw new InvalidOperationException("GsplatTrajectoryFlow component missing from live preview scene");

        // The isolated mist acceptance deliberately disables this component in
        // its copied scene. A live preview is the combined production view, so
        // restore the existing TrajectoryFlowNet component without changing any
        // of its accepted transport parameters or segmentation volumes.
        waterFlow.enabled = true;
        var bridge = UnityEngine.Object.FindFirstObjectByType<TrajectoryFlowNetBridge>(
            FindObjectsInactive.Include);
        if (bridge == null)
            throw new InvalidOperationException("TrajectoryFlowNetBridge component missing from live preview scene");
        bridge.enabled = true;
        return waterFlow;
    }

    [MenuItem("JST/Water Mist/Open Isolated Live Preview")]
    public static void OpenIsolatedLivePreviewFromMenu()
    {
        ScheduleAfterEditMode(OpenLivePreview);
    }

    [MenuItem("JST/Water Mist/Run Isolated Acceptance")]
    public static void RunIsolatedAcceptanceFromMenu()
    {
        SessionState.SetString(StageKey, "prepare");
        ScheduleAfterEditMode(() =>
        {
            EditorApplication.update -= WaitForEditMode;
            EditorApplication.update += WaitForEditMode;
        });
    }

    static void ScheduleAfterEditMode(Action action)
    {
        if (!EditorApplication.isPlayingOrWillChangePlaymode)
        {
            EditorApplication.delayCall += () => action();
            return;
        }

        void ContinueAfterPlay(PlayModeStateChange state)
        {
            if (state != PlayModeStateChange.EnteredEditMode) return;
            EditorApplication.playModeStateChanged -= ContinueAfterPlay;
            EditorApplication.delayCall += () => action();
        }

        EditorApplication.playModeStateChanged += ContinueAfterPlay;
        EditorApplication.isPlaying = false;
    }

    static void Bootstrap()
    {
        // Keep file-triggered water acceptance dormant while the courier is being
        // inspected in the production landscape. Its session stage is preserved.
        if (WorldPreviewActive)
            return;

        string stage = SessionState.GetString(StageKey, string.Empty);
        if (File.Exists(PreviewRequest))
        {
            File.Delete(PreviewRequest);
            SessionState.EraseString(StageKey);
            if (EditorApplication.isPlaying) EditorApplication.isPlaying = false;
            EditorApplication.update -= OpenLivePreview;
            EditorApplication.update += OpenLivePreview;
            return;
        }
        if (File.Exists(Request))
        {
            File.Delete(Request);
            SessionState.SetString(StageKey, "prepare");
            if (EditorApplication.isPlaying) EditorApplication.isPlaying = false;
            EditorApplication.update -= WaitForEditMode;
            EditorApplication.update += WaitForEditMode;
            return;
        }
        if (stage == "prepare")
        {
            EditorApplication.update -= WaitForEditMode;
            EditorApplication.update += WaitForEditMode;
        }
        else if (stage == "entering" || stage == "running")
        {
            EditorApplication.update -= WaitForPlayMode;
            EditorApplication.update += WaitForPlayMode;
        }
        else if (stage == "restore")
        {
            EditorApplication.update -= RestoreMainScene;
            EditorApplication.update += RestoreMainScene;
        }
    }

    static void OpenLivePreview()
    {
        if (WorldPreviewActive)
        {
            EditorApplication.update -= OpenLivePreview;
            return;
        }
        if (EditorApplication.isPlayingOrWillChangePlaymode) return;
        EditorApplication.update -= OpenLivePreview;
        Scene scene = EditorSceneManager.OpenScene(TestScene, OpenSceneMode.Single);
        var mist = UnityEngine.Object.FindFirstObjectByType<JstWaterMist>(FindObjectsInactive.Include);
        if (mist == null) throw new InvalidOperationException("JstWaterMist component missing from live preview scene");
        mist.enabled = true;
        mist.SimulationEnabled = true;
        mist.GenerationEnabled = true;
        var waterFlow = EnsureProductionWaterEnabled();
        EditorSceneManager.MarkSceneDirty(scene);
        EditorSceneManager.SaveScene(scene);
        Debug.Log("JST_WATER_MIST_LIVE_PREVIEW_READY scene=" + TestScene
            + " trajectoryFlow=" + waterFlow.enabled
            + " river=true waterfall=true");
        EditorApplication.isPlaying = true;
    }

    static void WaitForEditMode()
    {
        if (WorldPreviewActive)
        {
            EditorApplication.update -= WaitForEditMode;
            return;
        }
        if (EditorApplication.isPlayingOrWillChangePlaymode) return;
        EditorApplication.update -= WaitForEditMode;
        Directory.CreateDirectory(Output);
        if (!AssetDatabase.CopyAsset(MainScene, TestScene))
        {
            if (AssetDatabase.LoadAssetAtPath<SceneAsset>(TestScene) == null)
                throw new InvalidOperationException("Could not create isolated mist test scene");
        }
        AssetDatabase.Refresh();
        Scene scene = EditorSceneManager.OpenScene(TestScene, OpenSceneMode.Single);
        var mist = UnityEngine.Object.FindFirstObjectByType<JstWaterMist>(FindObjectsInactive.Include);
        if (mist == null) throw new InvalidOperationException("JstWaterMist component missing from isolated scene");
        mist.enabled = true;
        mist.SimulationEnabled = true;
        mist.GenerationEnabled = true;
        // Visual isolation only: freeze the production water animation in the
        // copied scene so fixed-camera frame differences measure Eulerian mist,
        // not the independent TrajectoryFlowNet river/waterfall transport.
        var waterFlow = UnityEngine.Object.FindFirstObjectByType<GsplatTrajectoryFlow>(
            FindObjectsInactive.Include);
        if (waterFlow != null) waterFlow.enabled = false;
        var oldSplash = UnityEngine.Object.FindFirstObjectByType<JstImpactSplash>(FindObjectsInactive.Include);
        if (oldSplash != null) oldSplash.enabled = false;
        EditorSceneManager.MarkSceneDirty(scene);
        EditorSceneManager.SaveScene(scene);
        SessionState.SetString(StageKey, "entering");
        EditorApplication.isPlaying = true;
        EditorApplication.update += WaitForPlayMode;
    }

    static void WaitForPlayMode()
    {
        if (WorldPreviewActive)
        {
            EditorApplication.update -= WaitForPlayMode;
            return;
        }
        if (!EditorApplication.isPlaying) return;
        EditorApplication.update -= WaitForPlayMode;
        started = EditorApplication.timeSinceStartup;
        shot0 = fixedB = fixedC = shot1 = shot2 = shot3 = sourceStopped = false;
        maxMist = 0;
        lateVelocityChangeMax = 0;
        lateDensityChangeMax = 0;
        massAtStop = 0;
        lastDecayMass = 0;
        decayMonotonic = true;
        if (Camera.main != null) cameraStart = Camera.main.transform.rotation;
        SessionState.SetString(StageKey, "running");
        EditorApplication.update += Run;
    }

    static void Run()
    {
        if (WorldPreviewActive)
        {
            EditorApplication.update -= Run;
            return;
        }
        if (!EditorApplication.isPlaying) return;
        var mist = UnityEngine.Object.FindFirstObjectByType<JstWaterMist>();
        if (mist == null) { Finish(null, 0); return; }
        double elapsed = EditorApplication.timeSinceStartup - started;
        maxMist = Mathf.Max(maxMist, mist.LastMistCount);
        if (mist.StepCount >= 250)
        {
            lateVelocityChangeMax = Mathf.Max(lateVelocityChangeMax, mist.VelocityChangeL2);
            lateDensityChangeMax = Mathf.Max(lateDensityChangeMax, mist.DensityChangeL2);
        }
        if (!shot0 && mist.StepCount >= 100) { Capture("00-fixed-a.png"); shot0 = true; }
        if (!fixedB && mist.StepCount >= 135) { Capture("00-fixed-b.png"); fixedB = true; }
        if (!fixedC && mist.StepCount >= 170) { Capture("00-fixed-c.png"); fixedC = true; }
        if (Camera.main != null && mist.StepCount >= 180 && mist.StepCount < 260)
            Camera.main.transform.rotation = cameraStart * Quaternion.Euler(0, 8, 0);
        if (!shot1 && mist.StepCount >= 220) { Capture("01-horizontal.png"); shot1 = true; }
        if (Camera.main != null && mist.StepCount >= 260 && mist.StepCount < 340)
            Camera.main.transform.rotation = cameraStart * Quaternion.Euler(-6, 0, 0);
        if (!shot2 && mist.StepCount >= 300) { Capture("02-vertical.png"); shot2 = true; }
        if (Camera.main != null && mist.StepCount >= 340) Camera.main.transform.rotation = cameraStart;
        if (!sourceStopped && mist.StepCount >= 400)
        {
            massAtStop = mist.DensityMass;
            lastDecayMass = massAtStop;
            mist.GenerationEnabled = false;
            sourceStopped = true;
        }
        else if (sourceStopped)
        {
            if (mist.DensityMass > lastDecayMass + Mathf.Max(1e-5f, massAtStop * 1e-4f))
                decayMonotonic = false;
            lastDecayMass = mist.DensityMass;
        }
        if (!shot3 && mist.StepCount >= 600) { Capture("03-decayed.png"); shot3 = true; }
        if (mist.StepCount >= 620 || elapsed >= 180) Finish(mist, (float)elapsed);
    }

    static void Finish(JstWaterMist mist, float elapsed)
    {
        EditorApplication.update -= Run;
        float finalMass = mist != null ? mist.DensityMass : float.PositiveInfinity;
        bool decay = sourceStopped && finalMass < massAtStop * .55f;
        var report = new Report
        {
            passed = mist != null && !mist.FallbackLatched && mist.StepCount >= 600 && maxMist > 0 && decay && decayMonotonic && lateVelocityChangeMax > 1e-5f && lateDensityChangeMax > 1e-6f && shot0 && shot1 && shot2 && shot3,
            fallback = mist == null || mist.FallbackLatched,
            fallback_reason = mist == null ? "component_missing" : mist.FallbackReason,
            solver_steps = mist?.StepCount ?? 0,
            maximum_visible_mist_cells = maxMist,
            density_mass_before_source_stop = massAtStop,
            density_mass_after_decay = finalMass,
            source_off_decay = decay,
            source_off_decay_monotonic = decayMonotonic,
            camera_test_completed = shot0 && shot1 && shot2,
            maximum_late_velocity_change_l2 = lateVelocityChangeMax,
            velocity_remained_dynamic = lateVelocityChangeMax > 1e-5f,
            maximum_late_density_change_l2 = lateDensityChangeMax,
            density_remained_dynamic = lateDensityChangeMax > 1e-6f,
            duration_seconds = elapsed,
            scene = TestScene,
        };
        File.WriteAllText(Path.Combine(Output, "phase_b_report.json"), JsonUtility.ToJson(report, true));
        Debug.Log($"JST_WATER_MIST_ACCEPTANCE passed={report.passed} steps={report.solver_steps} mist={maxMist} decay={decay}");
        SessionState.SetString(StageKey, "restore");
        EditorApplication.isPlaying = false;
        EditorApplication.update += RestoreMainScene;
    }

    static void RestoreMainScene()
    {
        if (WorldPreviewActive)
        {
            EditorApplication.update -= RestoreMainScene;
            return;
        }
        if (EditorApplication.isPlayingOrWillChangePlaymode) return;
        EditorApplication.update -= RestoreMainScene;
        EditorSceneManager.OpenScene(MainScene, OpenSceneMode.Single);
        SessionState.EraseString(StageKey);
        AssetDatabase.Refresh();
    }

    static void Capture(string name, Rect? crop = null)
    {
        Camera camera = Camera.main;
        if (camera == null)
        {
            Debug.LogError("JST_MIST_CAPTURE_FAILED camera_missing");
            return;
        }
        const int width = 1280;
        const int height = 720;
        var target = RenderTexture.GetTemporary(width, height, 24,
            RenderTextureFormat.ARGB32, RenderTextureReadWrite.Default);
        RenderTexture previousTarget = camera.targetTexture;
        RenderTexture previousActive = RenderTexture.active;
        Rect area = crop ?? new Rect(0,0,width,height);
        var image = new Texture2D((int)area.width, (int)area.height, TextureFormat.RGB24, false);
        try
        {
            camera.targetTexture = target;
            camera.Render();
            if (name == "live-combined-b.png")
                File.WriteAllText(Path.Combine(Output,"live-asset-to-clip.txt"),
                    (camera.projectionMatrix * camera.worldToCameraMatrix *
                    UnityEngine.Object.FindFirstObjectByType<JstWaterMist>().transform.localToWorldMatrix).ToString("G9"));
            RenderTexture.active = target;
            image.ReadPixels(area, 0, 0, false);
            image.Apply(false, false);
            File.WriteAllBytes(Path.Combine(Output, name), image.EncodeToPNG());
            if (!crop.HasValue) Debug.Log("JST_MIST_CAMERA_CAPTURE " + name);
        }
        finally
        {
            camera.targetTexture = previousTarget;
            RenderTexture.active = previousActive;
            UnityEngine.Object.DestroyImmediate(image);
            RenderTexture.ReleaseTemporary(target);
        }
    }
}
