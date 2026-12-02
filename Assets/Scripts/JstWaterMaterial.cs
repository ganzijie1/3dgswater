using UnityEngine;

public static class JstWaterMaterial
{
    public static Material Create(bool waterfall)
    {
        Shader shader = Shader.Find("JST/Flow Water");
        if (shader == null)
            shader = Shader.Find("Unlit/Transparent");
        var material = new Material(shader)
        {
            name = waterfall ? "JST Waterfall Flow Material" : "JST Height Field Water Material",
            // Draw after the splat world so the shader can classify the actual
            // visible background and reject every non-water pixel.
            renderQueue = 3100
        };
        material.SetFloat("_Waterfall", waterfall ? 1f : 0f);
        material.SetColor("_ShallowColor", waterfall
            ? new Color(0.36f, 0.88f, 1f, 0.42f)
            : new Color(0.05f, 0.66f, 0.78f, 0.36f));
        material.SetColor("_DeepColor", waterfall
            ? new Color(0.12f, 0.52f, 0.78f, 0.34f)
            : new Color(0.015f, 0.24f, 0.42f, 0.34f));
        return material;
    }
}
