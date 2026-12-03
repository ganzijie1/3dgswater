using System;
using UnityEditor;
using UnityEngine;

public static class JstCollisionCandidateValidator
{
    const string AssetPath = "Assets/JST/Collision/JST2_StaticCollision_Candidate.fbx";
    const string PrefabPath = "Assets/JST/Collision/JST2_StaticCollision_Candidate.prefab";

    public static void ValidateFromCommandLine()
    {
        try
        {
            AssetDatabase.ImportAsset(AssetPath, ImportAssetOptions.ForceSynchronousImport |
                ImportAssetOptions.ForceUpdate);
            var root = AssetDatabase.LoadAssetAtPath<GameObject>(AssetPath);
            if (!root)
                throw new InvalidOperationException($"Unity could not import {AssetPath}");

            var instance = UnityEngine.Object.Instantiate(root);
            instance.name = "JST collision validation instance";
            var filters = instance.GetComponentsInChildren<MeshFilter>(true);
            if (filters.Length == 0)
                throw new InvalidOperationException("Imported collision FBX has no meshes");

            var bounds = new Bounds();
            var initialized = false;
            long vertices = 0;
            long triangles = 0;
            foreach (var filter in filters)
            {
                var mesh = filter.sharedMesh;
                if (!mesh) continue;
                Debug.Log($"JST_COLLISION_NODE name={filter.name} " +
                    $"localPosition={filter.transform.localPosition} " +
                    $"localRotation={filter.transform.localRotation.eulerAngles} " +
                    $"localScale={filter.transform.localScale} meshBounds={mesh.bounds}");
                vertices += mesh.vertexCount;
                triangles += mesh.GetIndexCount(0) / 3;
                var local = mesh.bounds;
                var min = local.min;
                var max = local.max;
                for (var x = 0; x < 2; ++x)
                for (var y = 0; y < 2; ++y)
                for (var z = 0; z < 2; ++z)
                {
                    var point = filter.transform.localToWorldMatrix.MultiplyPoint3x4(new Vector3(
                        x == 0 ? min.x : max.x,
                        y == 0 ? min.y : max.y,
                        z == 0 ? min.z : max.z));
                    if (!initialized)
                    {
                        bounds = new Bounds(point, Vector3.zero);
                        initialized = true;
                    }
                    else bounds.Encapsulate(point);
                }
            }

            if (!initialized || triangles < 40000 || triangles > 100000)
                throw new InvalidOperationException($"Unexpected collision complexity: {triangles} triangles");
            if (bounds.min.y < -2f || bounds.max.y < 10f)
                throw new InvalidOperationException($"Collision appears vertically inverted: {bounds}");
            if (bounds.size.x > 100f || bounds.size.y > 100f || bounds.size.z > 100f)
                throw new InvalidOperationException($"Collision scale is implausible: {bounds}");

            var collisionMesh = filters[0].sharedMesh;
            Physics.BakeMesh(collisionMesh.GetEntityId(), false);

            var prefabRoot = new GameObject("JST2 Static Collision Candidate (Disabled)");
            var collider = prefabRoot.AddComponent<MeshCollider>();
            collider.sharedMesh = collisionMesh;
            collider.convex = false;
            collider.cookingOptions = MeshColliderCookingOptions.CookForFasterSimulation |
                MeshColliderCookingOptions.EnableMeshCleaning |
                MeshColliderCookingOptions.WeldColocatedVertices |
                MeshColliderCookingOptions.UseFastMidphase;
            prefabRoot.SetActive(false);
            PrefabUtility.SaveAsPrefabAsset(prefabRoot, PrefabPath);
            UnityEngine.Object.DestroyImmediate(prefabRoot);

            Debug.Log($"JST_COLLISION_VALID " +
                $"meshes={filters.Length} vertices={vertices} triangles={triangles} " +
                $"min={bounds.min} max={bounds.max} size={bounds.size} prefab={PrefabPath}");
            UnityEngine.Object.DestroyImmediate(instance);
            EditorApplication.Exit(0);
        }
        catch (Exception exception)
        {
            Debug.LogException(exception);
            EditorApplication.Exit(1);
        }
    }
}
