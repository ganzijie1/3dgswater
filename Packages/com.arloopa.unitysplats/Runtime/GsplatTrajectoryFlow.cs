using UnityEngine;

namespace Gsplat
{
    [DisallowMultipleComponent]
    [AddComponentMenu("UnitySplats/TrajectoryFlowNet Water Animator")]
    public sealed class GsplatTrajectoryFlow : MonoBehaviour
    {
        static readonly Vector3 JstWaterfallCenter = new(-4.55f, 3.5f, 7.65f);
        static readonly Vector3 JstWaterfallExtents = new(2.35f, 4.4f, 1.6f);
        static readonly Vector3 JstRiverCenter = new(0f, -0.15f, 6.15f);
        static readonly Vector3 JstRiverExtents = new(5.6f, 0.75f, 8.4f);

        [Header("TrajectoryFlowNet water deformation")]
        [Min(0.01f)] public float LoopSpeed = 0.36f;
        [Min(0f)] public float Displacement = 0.42f;
        [Range(0f, 1f)] public float RandomPhase = 0.02f;
        [Range(0f, 2f)] public float FlowGain = 0.65f;
        [HideInInspector] public bool DebugMask;

        [Header("Water segmentation volumes (asset local space)")]
        public Vector3 WaterfallCenter = new(-4.55f, 3.5f, 7.65f);
        public Vector3 WaterfallHalfExtents = new(2.35f, 4.4f, 1.6f);
        public Vector3 RiverCenter = new(0f, -0.15f, 6.15f);
        public Vector3 RiverHalfExtents = new(5.6f, 0.75f, 8.4f);

        [System.NonSerialized] public bool CameraInteracting;

        public Vector4 AnimationParameters =>
            new(LoopSpeed, Displacement, RandomPhase, FlowGain);
        public Vector4 WaterfallCenterData =>
            new(WaterfallCenter.x, WaterfallCenter.y, WaterfallCenter.z, 0f);
        public Vector4 WaterfallExtentsData =>
            new(WaterfallHalfExtents.x, WaterfallHalfExtents.y, WaterfallHalfExtents.z, 0f);
        public Vector4 RiverCenterData =>
            new(RiverCenter.x, RiverCenter.y, RiverCenter.z, 0f);
        public Vector4 RiverExtentsData =>
            new(RiverHalfExtents.x, RiverHalfExtents.y, RiverHalfExtents.z, 0f);

        public Texture FieldTexture { get; set; }

        public void ConfigureJstWaterVolumes()
        {
            WaterfallCenter = JstWaterfallCenter;
            WaterfallHalfExtents = JstWaterfallExtents;
            RiverCenter = JstRiverCenter;
            RiverHalfExtents = JstRiverExtents;
            LoopSpeed = 0.36f;
            Displacement = 0.42f;
            RandomPhase = 0.02f;
            DebugMask = false;
        }

        void OnEnable() => ConfigureJstWaterVolumes();
    }
}
