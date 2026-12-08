using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using UnityEngine;

namespace Gsplat
{
    [DisallowMultipleComponent]
    [AddComponentMenu("UnitySplats/TrajectoryFlowNet Water Animator")]
    public sealed class GsplatTrajectoryFlow : MonoBehaviour
    {
        public GraphicsBuffer MistBackground { get; set; }
        [StructLayout(LayoutKind.Sequential)]
        struct AppearanceRecord
        {
            public uint Upstream;
            public uint Owner;
            public uint SpeedBits;
            public uint Reserved;
        }
        static readonly Vector3 JstWaterfallCenter = new(-4.55f, 3.5f, 7.65f);
        static readonly Vector3 JstWaterfallExtents = new(2.35f, 4.4f, 1.6f);
        static readonly Vector3 JstRiverCenter = new(0f, -0.15f, 6.15f);
        static readonly Vector3 JstRiverExtents = new(5.6f, 0.75f, 8.4f);

        [Header("TrajectoryFlowNet water deformation")]
        [Min(0.01f)] public float LoopSpeed = 0.36f;
        [Min(0f)] public float Displacement = 0.42f;
        [Range(0f, 2f)] public float FlowGain = 0.65f;
        [HideInInspector] public bool DebugMask;

        [Header("Water segmentation volumes (asset local space)")]
        public Vector3 WaterfallCenter = new(-4.55f, 3.5f, 7.65f);
        public Vector3 WaterfallHalfExtents = new(2.35f, 4.4f, 1.6f);
        public Vector3 RiverCenter = new(0f, -0.15f, 6.15f);
        public Vector3 RiverHalfExtents = new(5.6f, 0.75f, 8.4f);

        [System.NonSerialized] public bool CameraInteracting;

        public GraphicsBuffer AppearanceMapBuffer { get; private set; }
        public int AppearanceMapCount { get; private set; }
        float m_nextMapLoadAttempt;
        bool m_missingMapLogged;

        public Vector4 AnimationParameters =>
            new(LoopSpeed, Displacement, 0f, FlowGain);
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
            DebugMask = false;
        }

        void OnEnable()
        {
            ConfigureJstWaterVolumes();
            LoadAppearanceMap();
        }

        void Update()
        {
            // Editor domain reload can enable this component before the large
            // TextAsset import finishes. Retry at a bounded rate and stop as
            // soon as the immutable GPU map has been created.
            if (AppearanceMapBuffer != null || Time.realtimeSinceStartup < m_nextMapLoadAttempt)
                return;
            m_nextMapLoadAttempt = Time.realtimeSinceStartup + 1f;
            LoadAppearanceMap();
        }

        void OnDisable()
        {
            AppearanceMapBuffer?.Dispose();
            AppearanceMapBuffer = null;
            AppearanceMapCount = 0;
        }

        void LoadAppearanceMap()
        {
            TextAsset asset = Resources.Load<TextAsset>(
                "TrajectoryFlowNet/jst_appearance_transport");
            if (!asset)
            {
                if (!m_missingMapLogged)
                {
                    Debug.LogWarning("JST TrajectoryFlowNet appearance transport is not installed yet; waiting for import.");
                    m_missingMapLogged = true;
                }
                return;
            }
            m_missingMapLogged = false;
            using var stream = new MemoryStream(asset.bytes, false);
            using var reader = new BinaryReader(stream);
            string magic = Encoding.ASCII.GetString(reader.ReadBytes(8));
            int version = reader.ReadInt32();
            int count = reader.ReadInt32();
            if (magic != "JSTFLOW2" || version != 1 || count <= 0
                || stream.Length != 16L + count * 16L)
                throw new InvalidDataException("Malformed JST TrajectoryFlowNet transport map.");
            var records = new AppearanceRecord[count];
            for (int index = 0; index < count; ++index)
            {
                records[index].Upstream = reader.ReadUInt32();
                records[index].Owner = reader.ReadUInt32();
                records[index].SpeedBits = reader.ReadUInt32();
                records[index].Reserved = reader.ReadUInt32();
            }
            AppearanceMapBuffer = new GraphicsBuffer(
                GraphicsBuffer.Target.Structured, count, sizeof(uint) * 4)
            {
                name = "JST TrajectoryFlowNet Appearance Map"
            };
            AppearanceMapBuffer.SetData(records);
            AppearanceMapCount = count;
            Debug.Log($"JST_TRAJECTORY_FLOW_MAP_LOADED count={count:N0} bytes={asset.bytes.Length:N0}");
        }
    }
}
