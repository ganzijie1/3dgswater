Shader "JST/ImpactSplashDroplet"
{
    Properties { _BaseColor ("Water Colour", Color) = (0.25,0.75,0.85,0.55) }
    SubShader
    {
        Tags { "Queue"="Transparent+10" "RenderType"="Transparent" }
        Pass
        {
            Blend SrcAlpha OneMinusSrcAlpha
            ZWrite Off
            Cull Back
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"
            struct appdata { float4 vertex : POSITION; float3 normal : NORMAL; };
            struct v2f { float4 position : SV_POSITION; float3 normal : TEXCOORD0; };
            float4 _BaseColor;
            v2f vert(appdata v)
            {
                v2f o;
                o.position = UnityObjectToClipPos(v.vertex);
                o.normal = UnityObjectToWorldNormal(v.normal);
                return o;
            }
            float4 frag(v2f i) : SV_Target
            {
                float light = 0.58 + 0.42 * saturate(dot(normalize(i.normal), normalize(float3(-0.25,0.8,-0.5))));
                return float4(_BaseColor.rgb * light, _BaseColor.a);
            }
            ENDHLSL
        }
    }
}
