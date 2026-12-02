using System.IO;
using UnityEditor;
using UnityEngine;

[InitializeOnLoad]
public static class JstFlowAcceptanceRunner
{
    const string RequestPath = "Temp/JstFlowAcceptance.request";
    static double startedAt;
    static Transform player;
    static Quaternion initialRotation;
    static int stage;
    static bool enterRequested;

    static JstFlowAcceptanceRunner()
    {
        EditorApplication.delayCall += StartIfRequested;
        EditorApplication.playModeStateChanged += OnPlayModeChanged;
    }

    static void StartIfRequested()
    {
        if (!File.Exists(RequestPath) || EditorApplication.isPlayingOrWillChangePlaymode)
            return;
        File.Delete(RequestPath);
        enterRequested = true;
        EditorApplication.update += EnterWhenReady;
    }

    public static void RunFromCommandLine()
    {
        enterRequested = true;
        EditorApplication.update -= EnterWhenReady;
        EditorApplication.update += EnterWhenReady;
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
        if (change != PlayModeStateChange.EnteredPlayMode)
            return;
        startedAt = EditorApplication.timeSinceStartup;
        player = GameObject.Find("Player Camera")?.transform;
        initialRotation = player ? player.rotation : Quaternion.identity;
        stage = 0;
        Directory.CreateDirectory("Logs/JstFlowAcceptance");
        EditorApplication.update += Observe;
        Debug.Log("JST_FLOW_ACCEPTANCE_BEGIN duration=35s geometry=fixed opacity=fixed");
    }

    static void Observe()
    {
        if (!EditorApplication.isPlaying)
        {
            EditorApplication.update -= Observe;
            return;
        }
        double elapsed = EditorApplication.timeSinceStartup - startedAt;
        if (stage == 0 && elapsed >= 5.0)
        {
            Capture("05s-static.png");
            stage++;
        }
        else if (stage == 1 && elapsed >= 12.0)
        {
            if (player) player.rotation = initialRotation * Quaternion.Euler(0f, 18f, 0f);
            Capture("12s-camera-right.png");
            stage++;
        }
        else if (stage == 2 && elapsed >= 22.0)
        {
            if (player) player.rotation = initialRotation * Quaternion.Euler(0f, -18f, 0f);
            Capture("22s-camera-left.png");
            stage++;
        }
        else if (stage == 3 && elapsed >= 35.0)
        {
            if (player) player.rotation = initialRotation;
            Capture("35s-restored.png");
            Debug.Log("JST_FLOW_ACCEPTANCE_35S_COMPLETE");
            EditorApplication.update -= Observe;
            stage++;
        }
    }

    static void Capture(string fileName)
    {
        ScreenCapture.CaptureScreenshot(Path.Combine(
            "Logs/JstFlowAcceptance", fileName));
    }
}
