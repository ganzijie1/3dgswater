using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using System.IO;
using Gsplat;

[InitializeOnLoad]
public static class JstWorldSetup
{
    // PINOC iteration 2 visual world plus its separately derived static collision candidate.
    private const string ScenePath = "Assets/Scenes/JSTWorld.unity";
    private const string SpzPath = "Assets/JST/PINOC_20261204/JST-2-iter2.spz";
    private const string ColliderPath = "Assets/JST/PINOC_20261204/JST-2-iter2-collider.obj";
    private const string ColliderObjectName = "JST-2 PINOC Collider Candidate";
    static JstWorldSetup()
    {
        EditorApplication.delayCall += EnsureSceneWhenReady;
        EditorApplication.playModeStateChanged += OnPlayModeStateChanged;
    } // bounded water setup

    private static void OnPlayModeStateChanged(PlayModeStateChange state)
    {
        if (state == PlayModeStateChange.EnteredEditMode)
            EditorApplication.delayCall += EnsureSceneWhenReady;
    }

    private static void EnsureSceneWhenReady()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode)
            return;
        AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
        EnsureScene();
    }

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
            renderer.gameObject.name = "JST-2 PINOC Iteration 2 SPZ";
        }

        EnsureCollider();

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
        {
            firstPerson.SetTranslationEnabled(true);
            firstPerson.ConfigureMovement(0.65f, 1.8f, -3.9f);
        }
        var characterController = player.GetComponent<CharacterController>();
        if (characterController == null)
            characterController = player.AddComponent<CharacterController>();
        characterController.height = 0.5f;
        characterController.radius = 0.14f;
        characterController.center = new Vector3(0f, -0.25f, 0f);
        characterController.stepOffset = 0.08f;
        characterController.slopeLimit = 50f;
        characterController.skinWidth = 0.02f;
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
        // This map is regenerated from the PINOC iteration-2 SPZ itself: source
        // panorama semantics, visible-depth ownership, and mutually exclusive
        // river/waterfall labels all use the new Gaussian ordering.
        trajectoryFlow.enabled = true;
        var trajectoryBridge = renderer.GetComponent<TrajectoryFlowNetBridge>();
        if (trajectoryBridge == null)
            trajectoryBridge = renderer.gameObject.AddComponent<TrajectoryFlowNetBridge>();
        trajectoryBridge.enabled = true;
        var impactSplash = renderer.GetComponent<JstImpactSplash>();
        if (impactSplash == null)
            impactSplash = renderer.gameObject.AddComponent<JstImpactSplash>();
        impactSplash.enabled = true;
        Selection.activeGameObject = player;
        EditorSceneManager.SaveScene(scene, ScenePath);
        AssetDatabase.SaveAssets();
    }

    private static void EnsureCollider()
    {
        var colliderPrefab = AssetDatabase.LoadAssetAtPath<GameObject>(ColliderPath);
        if (colliderPrefab == null)
            return;

        var collisionRoot = GameObject.Find(ColliderObjectName);
        if (collisionRoot == null)
        {
            collisionRoot = PrefabUtility.InstantiatePrefab(colliderPrefab) as GameObject;
            if (collisionRoot == null)
                return;
            collisionRoot.name = ColliderObjectName;
        }

        collisionRoot.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
        // SPZ imports from RUB to Unity RUF by flipping Z. Mirror the source-frame
        // collision candidate once so it stays aligned with the rendered Gaussians.
        collisionRoot.transform.localScale = new Vector3(1f, 1f, -1f);
        collisionRoot.SetActive(true);
        SetStaticRecursively(collisionRoot);

        foreach (var meshRenderer in collisionRoot.GetComponentsInChildren<MeshRenderer>(true))
            meshRenderer.enabled = false;

        foreach (var filter in collisionRoot.GetComponentsInChildren<MeshFilter>(true))
        {
            if (filter.sharedMesh == null)
                continue;
            var meshCollider = filter.GetComponent<MeshCollider>();
            if (meshCollider == null)
                meshCollider = filter.gameObject.AddComponent<MeshCollider>();
            meshCollider.sharedMesh = filter.sharedMesh;
            meshCollider.convex = false;
            meshCollider.enabled = true;
        }
    }

    private static void SetStaticRecursively(GameObject root)
    {
        root.isStatic = true;
        foreach (Transform child in root.transform)
            SetStaticRecursively(child.gameObject);
    }
}
