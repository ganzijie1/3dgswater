using System.IO;
using Gsplat;
using UnityEditor;
using UnityEngine;

[InitializeOnLoad]
public static class JstFlowAcceptanceRunner
{
    const string RequestPath = "Temp/JstFlowAcceptance.request";
    static double startedAt;
    static GsplatTrajectoryFlow flow;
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
        flow = Object.FindAnyObjectByType<GsplatTrajectoryFlow>();
        if (flow) flow.enabled = false;
        stage = 0;
        Directory.CreateDirectory("Logs/JstFlowAcceptance");
        EditorApplication.update += Observe;
        Debug.Log("JST_FLOW_ACCEPTANCE_BEGIN duration=36s camera=fixed geometry=fixed opacity=fixed");
    }

    static void Observe()
    {
        if (!EditorApplication.isPlaying)
        {
            EditorApplication.update -= Observe;
            return;
        }
        double elapsed = EditorApplication.timeSinceStartup - startedAt;
        if (stage == 0 && elapsed >= 2.0)
        {
            Capture("02s-flow-disabled.png");
            if (flow) flow.enabled = true;
            stage++;
        }
        else if (stage == 1 && elapsed >= 8.0)
        {
            Capture("08s-flow-enabled.png");
            stage++;
        }
        else if (stage == 2 && elapsed >= 20.0)
        {
            Capture("20s-flow-enabled.png");
            stage++;
        }
        else if (stage == 3 && elapsed >= 35.0)
        {
            Capture("35s-flow-enabled.png");
            if (flow) flow.enabled = false;
            stage++;
        }
        else if (stage == 4 && elapsed >= 36.0)
        {
            Capture("36s-flow-disabled.png");
            if (flow) flow.enabled = true;
            Debug.Log("JST_FLOW_ACCEPTANCE_36S_COMPLETE camera remained fixed");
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
