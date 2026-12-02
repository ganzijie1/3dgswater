using UnityEditor;
using UnityEngine;

[InitializeOnLoad]
public static class TrajectoryFlowNetSceneActivation
{
    static TrajectoryFlowNetSceneActivation()
    {
        EditorApplication.delayCall += Activate;
    }

    private static void Activate()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode || Application.isPlaying)
            return;
        if (GameObject.Find("JST Dynamic Water Simulation") != null)
            return;
        JstWorldSetup.OpenWorld();
    }
}
