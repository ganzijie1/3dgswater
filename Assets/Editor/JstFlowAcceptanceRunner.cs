using System.IO;
using UnityEditor;
using UnityEngine;

[InitializeOnLoad]
public static class JstFlowAcceptanceRunner
{
    static string RequestPath => Path.Combine(
        Directory.GetParent(Application.dataPath)!.FullName,
        "Temp", "JstFlowAcceptance.request");
    const string ArmedKey = "JST.FlowAcceptance.Armed";
    static double startedAt;
    static int stage;
    static bool enterRequested;
    static bool splashSeen;
    static bool switchOffVerified;
    static bool failed;
    const int CaptureCount = 36;

    static JstFlowAcceptanceRunner()
    {
        EditorApplication.update += StartIfRequested;
        EditorApplication.delayCall += StartIfRequested;
        EditorApplication.playModeStateChanged += OnPlayModeChanged;
    }

    static void StartIfRequested()
    {
        if (!File.Exists(RequestPath))
            return;

        // Importing shaders, compute programs, or the one-million-entry flow map
        // while Play Mode is using their GraphicsBuffers can hang the D3D12 device.
        // Keep the request pending until Unity is safely back in Edit Mode.
        if (EditorApplication.isPlayingOrWillChangePlaymode
            || EditorApplication.isCompiling || EditorApplication.isUpdating)
            return;

        File.Delete(RequestPath);
        AssetDatabase.ImportAsset(
            "Packages/com.arloopa.unitysplats/Runtime/Shaders/Gsplat.shader",
            ImportAssetOptions.ForceUpdate | ImportAssetOptions.ForceSynchronousImport);
        AssetDatabase.ImportAsset(
            "Assets/Resources/JstTrajectoryFlowState.compute",
            ImportAssetOptions.ForceUpdate | ImportAssetOptions.ForceSynchronousImport);
        AssetDatabase.ImportAsset(
            "Assets/Resources/TrajectoryFlowNet/jst_appearance_transport.bytes",
            ImportAssetOptions.ForceUpdate | ImportAssetOptions.ForceSynchronousImport);
        SessionState.SetBool(ArmedKey, true);
        enterRequested = true;
        EditorApplication.update -= EnterWhenReady;
        EditorApplication.update += EnterWhenReady;
    }

    public static void RunFromCommandLine()
    {
        SessionState.SetBool(ArmedKey, true);
        enterRequested = true;
        EditorApplication.update -= EnterWhenReady;
        EditorApplication.update += EnterWhenReady;
    }

    [MenuItem("JST World/Run Flow Acceptance")]
    public static void RunFromMenu()
    {
        StartIfRequested();
    }

    static void EnterWhenReady()
    {
        if (!enterRequested || EditorApplication.isCompiling
            || EditorApplication.isUpdating || !UnityEngine.SceneManagement.SceneManager.GetActiveScene().IsValid())
            return;
        enterRequested = false;
        EditorApplication.update -= EnterWhenReady;
        Debug.Log("JST_FLOW_ACCEPTANCE_REQUEST_PLAY");
        EditorApplication.isPlaying = true;
    }

    static void OnPlayModeChanged(PlayModeStateChange change)
    {
        if (change != PlayModeStateChange.EnteredPlayMode
            || !SessionState.GetBool(ArmedKey, false))
            return;
        SessionState.EraseBool(ArmedKey);
        startedAt = EditorApplication.timeSinceStartup;
        stage = 0;
        splashSeen = false;
        switchOffVerified = false;
        failed = false;
        Directory.CreateDirectory("Logs/JstFlowAcceptance");
        EditorApplication.update += Observe;
        Debug.Log($"JST_WATER_SEQUENCE_BEGIN camera=fixed frames={CaptureCount} interval=1.0s");
    }

    static void Observe()
    {
        if (!EditorApplication.isPlaying)
        {
            EditorApplication.update -= Observe;
            return;
        }
        double elapsed = EditorApplication.timeSinceStartup - startedAt;
        if (stage < CaptureCount && elapsed >= 3.0 + stage)
        {
            var splash = Object.FindAnyObjectByType<JstImpactSplash>();
            var flow = Object.FindAnyObjectByType<Gsplat.GsplatTrajectoryFlow>();
            if (splash == null || splash.FallbackLatched || flow == null || !flow.enabled)
            {
                failed = true;
                Debug.LogError($"JST_SPLASH_ACCEPTANCE_FAIL stage={stage} reason={splash?.FallbackReason ?? "missing_component_or_main_flow"}");
            }
            int visible = splash != null ? splash.LastVisibleCount : 0;
            splashSeen |= visible > 0;
            if (stage == 10 && splash != null)
                splash.SplashEnabled = false;
            if (stage == 12 && splash != null)
            {
                switchOffVerified = visible == 0 && flow != null && flow.enabled;
                splash.SplashEnabled = true;
            }
            if (stage == 20)
            {
                var player = GameObject.Find("Player Camera");
                if (player != null)
                    player.transform.rotation = Quaternion.Euler(0, 7, 0);
            }
            if (stage == 26)
            {
                var player = GameObject.Find("Player Camera");
                if (player != null)
                    player.transform.rotation = Quaternion.Euler(-3, -7, 0);
            }
            Capture($"impact-flow-{stage:D2}.png");
            Debug.Log($"JST_SPLASH_OBSERVATION stage={stage} enabled={splash?.SplashEnabled} visible={visible} fallback={splash?.FallbackLatched}");
            stage++;
        }
        else if (stage == CaptureCount)
        {
            Debug.Log("JST_WATER_SEQUENCE_COMPLETE camera=fixed duration=38s");
            failed |= !splashSeen || !switchOffVerified;
            string report = $"{{\n  \"passed\": {(!failed).ToString().ToLowerInvariant()},\n  \"splash_seen\": {splashSeen.ToString().ToLowerInvariant()},\n  \"switch_off_verified\": {switchOffVerified.ToString().ToLowerInvariant()},\n  \"duration_seconds\": 38\n}}";
            File.WriteAllText(Path.Combine("Logs", "JstFlowAcceptance", "impact-acceptance.json"), report);
            Debug.Log(failed ? "JST_SPLASH_ACCEPTANCE_FAILED" : "JST_SPLASH_ACCEPTANCE_PASSED");
            EditorApplication.update -= Observe;
            stage++;
            if (Application.isBatchMode)
                EditorApplication.Exit(failed ? 5 : 0);
        }
    }

    static void Capture(string fileName)
    {
        string projectRoot = Directory.GetParent(Application.dataPath)!.FullName;
        string path = Path.Combine(projectRoot, "Logs", "JstFlowAcceptance", fileName);
        ScreenCapture.CaptureScreenshot(path);
        Debug.Log($"JST_WATERFALL_CAPTURE {path}");
    }
}
