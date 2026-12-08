Shader "JST/WaterMist"
{
    Properties
    {
        _DensityTex ("Eulerian Density", 3D) = "black" {}
        _ScatteringColor ("Neutral Water Mist", Color) = (0.96,0.98,1.0,1)
        _Extinction ("Extinction", Float) = 1.35
    }
    SubShader
    {
        Tags { "Queue"="Transparent+20" "RenderType"="Transparent" }
        Pass
        {
            Blend One OneMinusSrcAlpha
            ZWrite Off
            ZTest Always
            Cull Front
            HLSLPROGRAM
            #pragma target 3.0
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"
            sampler3D _DensityTex;
            float4 _ScatteringColor;
            float _Extinction;
            struct appdata { float4 vertex:POSITION; };
            struct v2f { float4 position:SV_POSITION; float3 local:TEXCOORD0; float3 world:TEXCOORD1; float4 screen:TEXCOORD2; };
            v2f vert(appdata v){v2f o;o.position=UnityObjectToClipPos(v.vertex);o.local=v.vertex.xyz;o.world=mul(unity_ObjectToWorld,v.vertex).xyz;o.screen=ComputeScreenPos(o.position);return o;}
            float4 frag(v2f i):SV_Target
            {
                float3 rayWorld=normalize(i.world-_WorldSpaceCameraPos);
                float3 rayLocal=mul((float3x3)unity_WorldToObject,rayWorld);
                float3 cameraLocal=mul(unity_WorldToObject,float4(_WorldSpaceCameraPos,1)).xyz;
                float3 safeDirection=rayLocal+sign(rayLocal)*1e-7+(1-step(1e-7,abs(rayLocal)))*1e-7;
                float3 inverseDirection=1.0/safeDirection;
                float3 slab0=(float3(-.5,-.5,-.5)-cameraLocal)*inverseDirection;
                float3 slab1=(float3(.5,.5,.5)-cameraLocal)*inverseDirection;
                float3 nearAxis=min(slab0,slab1);
                float3 farAxis=max(slab0,slab1);
                float entry=max(0,max(nearAxis.x,max(nearAxis.y,nearAxis.z)));
                float exit=min(farAxis.x,min(farAxis.y,farAxis.z));
                if(exit<=entry) discard;
                const int Steps=64;
                float stepLength=(exit-entry)/Steps;
                float3 stepVector=rayLocal*stepLength;
                float3 samplePosition=cameraLocal+rayLocal*(entry+stepLength*.5)+float3(.5,.5,.5);
                float transmittance=1;
                [loop] for(int s=0;s<Steps;++s)
                {
                    float rho=max(0,tex3D(_DensityTex,samplePosition).r);
                    transmittance*=exp(-_Extinction*rho*stepLength);
                    samplePosition+=stepVector;
                }
                float alpha=saturate(1-transmittance);
                return float4(_ScatteringColor.rgb*alpha,alpha);
            }
            ENDHLSL
        }
    }
}
