using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using System.IO;
using Gsplat;

[InitializeOnLoad]
public static class JstWorldSetup
{
    private const string ScenePath = "Assets/Scenes/JSTWorld.unity";
    private const string SpzPath = "Assets/JST/JST2_WaterfallWorld.spz";
    static JstWorldSetup() { EditorApplication.delayCall += EnsureScene; } // bounded water setup

    [MenuItem("JST World/Open JST Water World")]
    public static void OpenWorld()
    {
        EnsureScene();
        EditorSceneManager.OpenScene(ScenePath);
    }

    private static void EnsureScene()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode)
            return;
        Directory.CreateDirectory("Assets/Scenes");
        var scene = File.Exists(ScenePath)
            ? EditorSceneManager.OpenScene(ScenePath)
            : EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        var spz = AssetDatabase.LoadAssetAtPath<GsplatAsset>(SpzPath);
        var renderer = Object.FindAnyObjectByType<GsplatRenderer>();
        if (renderer == null)
        {
            var world = new GameObject("JST-2 Original SPZ v4");
            renderer = world.AddComponent<GsplatRenderer>();
        }
        if (spz != null)
        {
            renderer.GsplatAsset = spz;
            renderer.SHDegree = 0;
            renderer.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            renderer.transform.localScale = Vector3.one;
        }

        var player = GameObject.Find("Player Camera");
        if (player == null)
        {
            player = new GameObject("Player Camera");
            player.AddComponent<JstFirstPerson>();
            var cameraObject = new GameObject("Main Camera");
            cameraObject.tag = "MainCamera";
            cameraObject.transform.SetParent(player.transform);
            cameraObject.AddComponent<Camera>();
        }
        player.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
        var firstPerson = player.GetComponent<JstFirstPerson>();
        if (firstPerson != null)
            firstPerson.SetTranslationEnabled(false);
        var camera = player.GetComponentInChildren<Camera>();
        if (camera != null)
        {
            camera.transform.SetLocalPositionAndRotation(Vector3.zero, Quaternion.identity);
            camera.fieldOfView = 100f;
            camera.nearClipPlane = 0.01f;
            camera.farClipPlane = 100f;
        }
        var obsoleteWater = GameObject.Find("JST Dynamic Water Simulation");
        if (obsoleteWater != null)
            Object.DestroyImmediate(obsoleteWater);

        var trajectoryFlow = renderer.GetComponent<GsplatTrajectoryFlow>();
        if (trajectoryFlow == null)
            trajectoryFlow = renderer.gameObject.AddComponent<GsplatTrajectoryFlow>();
        trajectoryFlow.ConfigureJstWaterVolumes();
        if (renderer.GetComponent<TrajectoryFlowNetBridge>() == null)
            renderer.gameObject.AddComponent<TrajectoryFlowNetBridge>();
        Selection.activeGameObject = player;
        EditorSceneManager.SaveScene(scene, ScenePath);
        AssetDatabase.SaveAssets();
    }
}
