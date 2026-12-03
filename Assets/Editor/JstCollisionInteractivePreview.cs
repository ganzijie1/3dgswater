using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static class JstCollisionInteractivePreview
{
    private const string SourceScenePath = "Assets/Scenes/JSTWorld.unity";
    private const string PreviewScenePath = "Assets/JST/Collision/JST2_CollisionPreview.unity";
    private const string CollisionPrefabPath = "Assets/JST/Collision/JST2_StaticCollision_Candidate.prefab";
    private const string CollisionObjectName = "[PREVIEW] JST2 Static Collision";
    private const string OpenRequestPath = "Temp/JstCollisionPreview.open";

    [InitializeOnLoadMethod]
    private static void ProcessPendingOpenRequest()
    {
        if (AssetDatabase.IsAssetImportWorkerProcess())
            return;
        if (!File.Exists(OpenRequestPath))
            return;
        File.Delete(OpenRequestPath);
        // Run one editor tick later than startup scene setup, which intentionally
        // restores JSTWorld. The preview remains isolated from that source scene.
        EditorApplication.delayCall += OpenInteractivePreview;
    }

    [MenuItem("JST/Collision/Open Interactive Preview")]
    public static void OpenInteractivePreview()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode)
        {
            EditorApplication.playModeStateChanged -= OpenAfterReturningToEditMode;
            EditorApplication.playModeStateChanged += OpenAfterReturningToEditMode;
            EditorApplication.isPlaying = false;
            return;
        }
        SchedulePreviewBuild();
    }

    private static void OpenAfterReturningToEditMode(PlayModeStateChange state)
    {
        if (state != PlayModeStateChange.EnteredEditMode)
            return;
        EditorApplication.playModeStateChanged -= OpenAfterReturningToEditMode;
        SchedulePreviewBuild();
    }

    private static void SchedulePreviewBuild()
    {
        EditorApplication.delayCall += () =>
        {
            try
            {
                AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
                BuildPreviewScene();
                EditorApplication.delayCall += () =>
                {
                    if (!EditorApplication.isPlayingOrWillChangePlaymode)
                        EditorApplication.isPlaying = true;
                };
                Debug.Log("JST_COLLISION_PREVIEW_READY controls=WASD/QE/Shift scene=" + PreviewScenePath);
            }
            catch (Exception exception)
            {
                Debug.LogException(exception);
            }
        };
    }

    public static void BuildPreviewFromCommandLine()
    {
        try
        {
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            BuildPreviewScene();
            Debug.Log("JST_COLLISION_PREVIEW_VALID scene=" + PreviewScenePath);
            EditorApplication.Exit(0);
        }
        catch (Exception exception)
        {
            Debug.LogException(exception);
            EditorApplication.Exit(1);
        }
    }

    private static void BuildPreviewScene()
    {
        var source = AssetDatabase.LoadAssetAtPath<SceneAsset>(SourceScenePath);
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(CollisionPrefabPath);
        if (source == null)
            throw new InvalidOperationException("Missing source scene: " + SourceScenePath);
        if (prefab == null)
            throw new InvalidOperationException("Missing collision prefab: " + CollisionPrefabPath);

        if (AssetDatabase.LoadAssetAtPath<SceneAsset>(PreviewScenePath) != null &&
            !AssetDatabase.DeleteAsset(PreviewScenePath))
            throw new InvalidOperationException("Could not replace generated preview scene: " + PreviewScenePath);
        if (!AssetDatabase.CopyAsset(SourceScenePath, PreviewScenePath))
            throw new InvalidOperationException("Could not copy source scene to preview scene");

        AssetDatabase.ImportAsset(PreviewScenePath, ImportAssetOptions.ForceSynchronousImport);
        Scene scene = EditorSceneManager.OpenScene(PreviewScenePath, OpenSceneMode.Single);

        var collision = (GameObject)PrefabUtility.InstantiatePrefab(prefab, scene);
        collision.name = CollisionObjectName;
        collision.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
        collision.transform.localScale = Vector3.one;
        collision.SetActive(true);

        MeshCollider meshCollider = collision.GetComponentInChildren<MeshCollider>(true);
        if (meshCollider == null || meshCollider.sharedMesh == null)
            throw new InvalidOperationException("Preview collision prefab has no usable MeshCollider");
        meshCollider.enabled = true;

        GameObject player = GameObject.Find("Player Camera");
        if (player == null)
            throw new InvalidOperationException("Source scene has no Player Camera object");

        var existingLook = player.GetComponent<JstFirstPerson>();
        if (existingLook != null)
            existingLook.SetTranslationEnabled(false);

        var controller = player.GetComponent<CharacterController>();
        if (controller == null)
            controller = player.AddComponent<CharacterController>();
        controller.height = 0.5f;
        controller.radius = 0.18f;
        controller.center = Vector3.zero;
        controller.stepOffset = 0.05f;
        controller.slopeLimit = 50f;
        controller.skinWidth = 0.04f;

        if (player.GetComponent<JstCollisionPreviewWalker>() == null)
            player.AddComponent<JstCollisionPreviewWalker>();

        EditorSceneManager.MarkSceneDirty(scene);
        if (!EditorSceneManager.SaveScene(scene, PreviewScenePath))
            throw new InvalidOperationException("Could not save preview scene");

        Selection.activeGameObject = collision;
        EditorGUIUtility.PingObject(collision);
    }

}
