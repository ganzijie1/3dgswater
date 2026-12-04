using System;
using System.IO;
using UnityEditor;
using UnityEngine;

public static class JstMultiviewCaptureLauncher
{
    const string RequestRelativePath = "Temp/JstMultiviewCapture.request.json";

    [Serializable]
    sealed class CaptureRequest
    {
        public string plan_path;
        public int max_frames;
    }

    [MenuItem("JST/Reconstruction/Capture Approved Source RGB/Smoke Test (16 frames)")]
    static void SmokeCapture() => BeginCapture(16);

    [MenuItem("JST/Reconstruction/Capture Approved Source RGB/Full Dataset")]
    static void FullCapture()
    {
        if (!EditorUtility.DisplayDialog(
                "Capture full JST multiview dataset",
                "This renders every calibrated frame and can take a long time. Continue?",
                "Capture",
                "Cancel"))
            return;
        BeginCapture(0);
    }

    static void BeginCapture(int maxFrames)
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode)
        {
            EditorUtility.DisplayDialog("JST capture", "Exit Play Mode before starting a calibrated capture.", "OK");
            return;
        }

        string projectRoot = Directory.GetParent(Application.dataPath).FullName;
        string workspaceRoot = Directory.GetParent(projectRoot).FullName;
        string defaultPlan = Path.Combine(workspaceRoot, "JST-Multiview-Dataset", "capture_plan.json");
        string selected = EditorUtility.OpenFilePanel("Select approved JST capture plan", Path.GetDirectoryName(defaultPlan), "json");
        if (string.IsNullOrWhiteSpace(selected))
            return;

        string requestPath = Path.Combine(projectRoot, RequestRelativePath);
        Directory.CreateDirectory(Path.GetDirectoryName(requestPath));
        File.WriteAllText(requestPath, JsonUtility.ToJson(new CaptureRequest
        {
            plan_path = Path.GetFullPath(selected),
            max_frames = maxFrames
        }, true));
        Debug.Log($"JST_RGB_CAPTURE_REQUEST plan={selected} maxFrames={(maxFrames == 0 ? "all" : maxFrames.ToString())}");
        EditorApplication.isPlaying = true;
    }
}
