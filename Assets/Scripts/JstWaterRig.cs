using UnityEngine;

public static class JstWaterRig
{
    public static GameObject Ensure()
    {
        GameObject root = GameObject.Find("JST Dynamic Water Simulation");
        if (root == null)
            root = new GameObject("JST Dynamic Water Simulation");

        Transform surface = root.transform.Find("Velocity Integrated Water Surface");
        if (surface == null)
        {
            var surfaceObject = new GameObject("Velocity Integrated Water Surface");
            surface = surfaceObject.transform;
            surface.SetParent(root.transform, false);
            surfaceObject.AddComponent<JstDynamicWater>();
        }
        // The current JST camera/world is upright. Keep the river below eye level;
        // the former +Y value belonged to the obsolete inverted-view setup.
        surface.SetPositionAndRotation(new Vector3(0f, 0.35f, 0f), Quaternion.identity);

        Transform waterfall = root.transform.Find("Gravity Waterfall");
        if (waterfall == null)
        {
            var waterfallObject = new GameObject("Gravity Waterfall");
            waterfall = waterfallObject.transform;
            waterfall.SetParent(root.transform, false);
            waterfallObject.AddComponent<JstWaterfall>();
        }
        // Anchor at the waterfall lip. JstWaterfall builds downward in local -Y.
        waterfall.SetPositionAndRotation(new Vector3(-4.55f, 6.2f, 0f), Quaternion.identity);
        Debug.Log("JST dynamic water rig ready: shallow-water surface + gravity waterfall");
        return root;
    }
}
