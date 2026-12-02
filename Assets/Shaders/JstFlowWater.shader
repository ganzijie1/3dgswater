Shader "JST/Flow Water"
{
    Properties
    {
        _ShallowColor ("Shallow Color", Color) = (0.05, 0.66, 0.78, 0.68)
        _DeepColor ("Deep Color", Color) = (0.015, 0.24, 0.42, 0.78)
        _FoamColor ("Foam Color", Color) = (0.84, 0.97, 1, 0.9)
        _Waterfall ("Waterfall", Float) = 0
    }
    SubShader
    {
        Tags { "Queue"="Transparent+100" "RenderType"="Transparent" }
        Blend SrcAlpha OneMinusSrcAlpha
        ZWrite Off
        Cull Off

        GrabPass { "_JstWaterBackground" }

        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            fixed4 _ShallowColor;
            fixed4 _DeepColor;
            fixed4 _FoamColor;
            float _Waterfall;
            sampler2D _TrajectoryFlowField;
            sampler2D _JstWaterBackground;

            struct appdata
            {
                float4 vertex : POSITION;
                float3 normal : NORMAL;
                float2 uv : TEXCOORD0;
                float4 color : COLOR;
            };

            struct v2f
            {
                float4 position : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 worldNormal : TEXCOORD1;
                float3 viewDirection : TEXCOORD2;
                float3 flow : TEXCOORD3;
                float4 screenPosition : TEXCOORD4;
            };

            v2f vert(appdata input)
            {
                v2f output;
                output.position = UnityObjectToClipPos(input.vertex);
                float3 worldPosition = mul(unity_ObjectToWorld, input.vertex).xyz;
                output.worldNormal = UnityObjectToWorldNormal(input.normal);
                output.viewDirection = normalize(_WorldSpaceCameraPos.xyz - worldPosition);
                output.uv = input.uv;
                output.flow = float3(input.color.r * 2.0 - 1.0,
                    input.color.b * 2.0 - 1.0, input.color.g);
                output.screenPosition = ComputeGrabScreenPos(output.position);
                return output;
            }

            fixed4 frag(v2f input) : SV_Target
            {
                float time = _Time.y;
                float2 uv = input.uv;
                // River features travel toward local -Z; waterfall features
                // travel from lip to impact (+V). The sampled pattern is the
                // actual TrajectoryFlowNet field, not procedural wind/waves.
                float riverSourceV = uv.y * 2.6 + time * 0.12;
                float fallSourceV = uv.y * 3.2 - time * 0.34;
                float2 learnedUv = float2(uv.x * lerp(1.8, 1.25, _Waterfall),
                    lerp(riverSourceV, fallSourceV, _Waterfall));
                float4 learned = tex2D(_TrajectoryFlowField, learnedUv);
                float detail = saturate(0.5 + learned.x * 0.28 - learned.y * 0.20
                    + learned.z * 0.42 - learned.w * 0.26);
                float speedEvidence = saturate(length(learned.xy) * 1.7
                    + length(learned.zw) * 0.8);
                float foam = smoothstep(0.42, 0.86, speedEvidence)
                    * lerp(0.16, 0.12, _Waterfall);
                float impactFoam = smoothstep(0.86, 1.0, uv.y) * 0.22;
                foam += _Waterfall * impactFoam;
                float fresnel = pow(1.0 - saturate(abs(dot(normalize(input.worldNormal), input.viewDirection))), 2.2);
                fixed4 color = lerp(_DeepColor, _ShallowColor, saturate(0.38 + fresnel * 0.72));
                color.rgb *= lerp(0.82, 1.18, detail);
                color.rgb = lerp(color.rgb, _FoamColor.rgb, saturate(foam));
                color.a = saturate(color.a + fresnel * 0.16 + foam * 0.18);
                float sideFade = smoothstep(0.0, 0.11, uv.x) * smoothstep(0.0, 0.11, 1.0 - uv.x);
                color.a *= lerp(1.0, sideFade, _Waterfall);
                float channelCenter = 0.5;
                float channelHalfWidth = lerp(0.40, 0.30, uv.y);
                float bankFade = smoothstep(0.0, 0.085, channelHalfWidth - abs(uv.x - channelCenter));
                float channelEndFade = smoothstep(0.0, 0.075, uv.y) * smoothstep(0.0, 0.075, 1.0 - uv.y);
                color.a *= lerp(bankFade * channelEndFade, 1.0, _Waterfall);
                fixed3 background = tex2Dproj(_JstWaterBackground,
                    UNITY_PROJ_COORD(input.screenPosition)).rgb;
                float greenBlueRatio = background.g / max(background.b, 0.001);
                float cyanWater = smoothstep(0.11, 0.24, background.b - background.r)
                    * smoothstep(0.07, 0.18, background.g - background.r)
                    * smoothstep(0.68, 0.82, greenBlueRatio)
                    * smoothstep(0.36, 0.55, background.b);
                float luminance = dot(background, float3(0.2126, 0.7152, 0.0722));
                float whiteWater = smoothstep(0.70, 0.91, luminance)
                    * smoothstep(0.025, 0.10, min(background.g, background.b) - background.r);
                float visibleWater = saturate(max(cyanWater, whiteWater));
                color.a *= visibleWater;
                return color;
            }
            ENDCG
        }
    }
}
