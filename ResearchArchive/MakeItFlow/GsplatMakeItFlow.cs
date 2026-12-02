using UnityEngine;

namespace Gsplat
{
    [DisallowMultipleComponent]
    [AddComponentMenu("UnitySplats/Make It Flow Animator")]
    public sealed class GsplatMakeItFlow : MonoBehaviour
    {
        static readonly Vector3 JstWaterfallCenter = new(-4.55f, 3.5f, 0f);
        static readonly Vector3 JstWaterfallExtents = new(2.75f, 4.4f, 20f);
        static readonly Vector3 JstRiverCenter = new(0f, 0.35f, 0f);
        static readonly Vector3 JstRiverExtents = new(17f, 1.6f, 18.5f);

        [Header("Paper animation")]
        [Min(0.01f)] public float LoopSpeed = 0.36f;
        [Min(0f)] public float Displacement = 0.42f;
        [Range(0f, 1f)] public float RandomPhase = 0.02f;
        [Range(0f, 2f)] public float FlowGain = 0.65f;

        [Header("Water segmentation volumes (asset local space)")]
        public Vector3 WaterfallCenter = new(-4.55f, 3.5f, 0f);
        public Vector3 WaterfallHalfExtents = new(2.75f, 4.4f, 20f);
        public Vector3 RiverCenter = new(0f, 0.35f, 0f);
        public Vector3 RiverHalfExtents = new(17f, 1.6f, 18.5f);

        // Runtime-only: a single displaced trajectory is used while the camera is being
        // dragged, because two independently depth-sorted transparent copies can pop.
        [System.NonSerialized] public bool CameraInteracting;

        public Vector4 AnimationParameters =>
            new(LoopSpeed, Displacement, RandomPhase, FlowGain);
        public Vector4 WaterfallCenterData => new(WaterfallCenter.x, WaterfallCenter.y, WaterfallCenter.z, 0f);
        public Vector4 WaterfallExtentsData => new(WaterfallHalfExtents.x, WaterfallHalfExtents.y, WaterfallHalfExtents.z, 0f);
        public Vector4 RiverCenterData => new(RiverCenter.x, RiverCenter.y, RiverCenter.z, 0f);
        public Vector4 RiverExtentsData => new(RiverHalfExtents.x, RiverHalfExtents.y, RiverHalfExtents.z, 0f);

        void OnEnable()
        {
            // The JST scene previously carried Play Mode overrides from its removed mesh-water
            // rig. Reapply the measured 3DGS-local water volumes whenever the renderer starts so
            // stale serialized values cannot leave visible water motionless.
            WaterfallCenter = JstWaterfallCenter;
            WaterfallHalfExtents = JstWaterfallExtents;
            RiverCenter = JstRiverCenter;
            RiverHalfExtents = JstRiverExtents;
            LoopSpeed = 0.36f;
            Displacement = 0.42f;
            RandomPhase = 0.02f;
        }
    }
}
