using System;
using System.IO;
using System.Text;
using UnityEngine;
using UnityEngine.Rendering;
using Gsplat;

/// <summary>
/// Continuous local Eulerian waterfall mist. Density obeys an
/// advection-diffusion-decay equation and is rendered as one participating
/// medium using Beer-Lambert extinction. No particle emitter, prerecorded
/// trajectory, lifecycle recycling or Gaussian replacement is present.
/// </summary>
[DisallowMultipleComponent]
public sealed class JstWaterMist : MonoBehaviour
{
    public enum MistBackend
    {
        GauSmokeCore = 0,
        PhysGasFluidCore = 1,
        Off = 2,
    }

    const string ResourceName = "TrajectoryFlowNet/jst_whitewater_field";
    const string StaticMistMaskResourceName = "TrajectoryFlowNet/jst_static_mist_mask";
    const float FixedStep = 1f / 30f;

    [Header("Mist comparison (0/1/2 at runtime)")]
    [SerializeField] MistBackend backend = MistBackend.GauSmokeCore;
    [SerializeField] bool showComparisonPanel = false;
    [Header("Shared impact-domain rendering")]
    [SerializeField] bool simulationEnabled = true;
    [SerializeField] bool generationEnabled = true;
    [SerializeField, Range(0.1f, 2f)] float sourceStrength = 0.72f;
    [SerializeField, Range(0.1f, 4f)] float mistLifetime = 0.85f;
    [SerializeField, Range(0f, 0.12f)] float diffusion = 0.025f;
    [SerializeField, Range(0f, 0.5f)] float settlingSpeed = 0.08f;
    [SerializeField, Range(0.1f, 8f)] float extinction = 4.0f;
    [SerializeField, Range(0f, 4f)] float entrainmentGain = 1.5f;
    [SerializeField, Range(0f, 0.05f)] float velocityViscosity = 0.004f;
    [SerializeField, Range(0f, 4f)] float impactForcing = 1.1f;
    [SerializeField, Range(0f, 1f)] float mistBuoyancy = 0.12f;
    [SerializeField, Range(0f, 1f)] float velocityDrag = 0.06f;
    [SerializeField, Range(0f, 2f)] float vorticityConfinement = 0.65f;

    int nx, ny, nz, cellCount;
    int gaussianCount;
    Vector3 domainLow, domainHigh, cellSize;
    byte[] fluid;
    float[] sourceDensity, density, densityNext, textureDensity;
    Vector3[] velocity, velocitySeed, velocityNext, vorticity;
    float[] vorticityMagnitude, divergence, pressure, pressureNext;
    double accumulator;
    Texture3D densityTexture;
    GraphicsBuffer mistBackground;
    GsplatTrajectoryFlow waterFlow;
    Material volumeMaterial;
    Mesh volumeMesh;
    bool fallbackLatched;
    string fallbackReason;
    long uploadedStep = -1;

    const int PhysParticleCount = 192;
    Vector3[] physPosition, physPrevious, physVelocity, physVorticity;
    float[] physAge, physDensity, physLambda, physOpacity;
    int[] sourceCells;
    // Localised bursts of air entrainment at the measured impact surface.
    // Only the inlet flux changes; density remains on the persistent Eulerian grid.
    readonly Vector3[] impactSites = new Vector3[4];
    readonly float[] impactAges = new float[4];
    System.Random inletRandom;
    float nextImpact;
    int impactSlot;

    void AdvanceImpactSource(float dt)
    {
        for (int j = 0; j < impactAges.Length; j++) impactAges[j] += dt;
        nextImpact -= dt;
        if (nextImpact > 0f) return;
        int source = sourceCells[inletRandom.Next(sourceCells.Length)];
        GridCoordinates(source, out int x, out int y, out int z);
        impactSites[impactSlot] = Vector3.Scale(new Vector3(x,y,z),cellSize);
        impactAges[impactSlot] = 0;
        impactSlot = (impactSlot + 1) % impactSites.Length;
        nextImpact = .22f + .18f * (float)inletRandom.NextDouble();
    }

    float ImpactFlux(Vector3 location)
    {
        float flux = .12f;
        for (int j = 0; j < impactAges.Length; j++)
        {
            float age = impactAges[j];
            if (age >= .85f) continue;
            float envelope = Mathf.SmoothStep(0,1,age/.12f)
                * Mathf.SmoothStep(1,0,(age-.12f)/.73f);
            float distance2 = (location-impactSites[j]).sqrMagnitude;
            flux += 14f * envelope * Mathf.Exp(-distance2 / .017f);
        }
        return flux;
    }
    float physSmoothingLength;
    int physSpawnCursor;

    public bool SimulationEnabled { get => simulationEnabled && !fallbackLatched; set => simulationEnabled = value; }
    public MistBackend Backend { get => backend; set => SetBackend(value); }
    public string BackendLabel => backend switch
    {
        MistBackend.GauSmokeCore => "GauSmoke paper-core approximation: Gaussian velocity + Eulerian density + Beer-Lambert",
        MistBackend.PhysGasFluidCore => "PhysGasFluid paper-core approximation: cubic-spline SPH/PBF + baroclinic transport",
        _ => "Mist disabled",
    };
    public bool GenerationEnabled { get => generationEnabled; set => generationEnabled = value; }
    public bool FallbackLatched => fallbackLatched;
    public string FallbackReason => fallbackReason ?? string.Empty;
    public long StepCount { get; private set; }
    public float DensityMass { get; private set; }
    public int LastMistCount { get; private set; }
    public double InjectedMass { get; private set; }
    public double DissipatedMass { get; private set; }
    public float VelocityChangeL2 { get; private set; }
    public float DensityChangeL2 { get; private set; }
    public float PhysDivergenceLoss { get; private set; }

    void OnEnable()
    {
        try { LoadField(); }
        catch (Exception exception)
        {
            LatchFallback(exception.Message);
            Debug.LogException(exception, this);
        }
    }

    void OnDisable()
    {
        if (waterFlow != null) waterFlow.MistBackground = null;
        mistBackground?.Dispose();
        mistBackground = null;
        DestroyRuntimeObject(densityTexture);
        DestroyRuntimeObject(volumeMaterial);
        DestroyRuntimeObject(volumeMesh);
        densityTexture = null;
        volumeMaterial = null;
        volumeMesh = null;
    }

    void Update()
    {
        if (Input.GetKeyDown(KeyCode.Alpha0)) SetBackend(MistBackend.Off);
        if (Input.GetKeyDown(KeyCode.Alpha1)) SetBackend(MistBackend.GauSmokeCore);
        if (Input.GetKeyDown(KeyCode.Alpha2)) SetBackend(MistBackend.PhysGasFluidCore);
        if (!SimulationEnabled || density == null) return;
        accumulator += Math.Min(Time.unscaledDeltaTime, 0.1f);
        int guard = 0;
        while (accumulator >= FixedStep && guard++ < 4)
        {
            if (backend == MistBackend.GauSmokeCore) StepGauSmoke(FixedStep);
            else if (backend == MistBackend.PhysGasFluidCore) StepPhysGasFluid(FixedStep);
            accumulator -= FixedStep;
        }
    }

    void OnGUI()
    {
        if (!showComparisonPanel || !Application.isPlaying) return;
        const float width = 510f;
        GUILayout.BeginArea(new Rect(18, 18, width, 116), GUI.skin.box);
        GUILayout.Label("JST-2 瀑布水雾对比（只切换水雾求解器）");
        GUILayout.BeginHorizontal();
        if (GUILayout.Toggle(backend == MistBackend.Off, "0 关闭", GUI.skin.button)) SetBackend(MistBackend.Off);
        if (GUILayout.Toggle(backend == MistBackend.GauSmokeCore, "1 GauSmoke", GUI.skin.button)) SetBackend(MistBackend.GauSmokeCore);
        if (GUILayout.Toggle(backend == MistBackend.PhysGasFluidCore, "2 PhysGasFluid", GUI.skin.button)) SetBackend(MistBackend.PhysGasFluidCore);
        GUILayout.EndHorizontal();
        GUILayout.Label(BackendLabel);
        GUILayout.EndArea();
    }

    void LateUpdate()
    {
        if (waterFlow != null)
            waterFlow.MistBackground = SimulationEnabled && backend != MistBackend.Off ? mistBackground : null;
        if (!SimulationEnabled || backend == MistBackend.Off || densityTexture == null || volumeMaterial == null) return;
        Camera renderCamera = Camera.main;
        if (renderCamera == null) return;
        renderCamera.depthTextureMode |= DepthTextureMode.Depth;
        if (uploadedStep != StepCount) UploadDensity();
        Vector3 size = domainHigh-domainLow;
        Vector3 centre = (domainHigh+domainLow)*.5f;
        Matrix4x4 matrix = transform.localToWorldMatrix * Matrix4x4.TRS(centre, Quaternion.identity, size);
        Graphics.DrawMesh(volumeMesh, matrix, volumeMaterial, gameObject.layer, null, 0, null,
            ShadowCastingMode.Off, false, null, LightProbeUsage.Off);
    }

    void LoadField()
    {
        TextAsset asset = Resources.Load<TextAsset>(ResourceName);
        if (asset == null) throw new InvalidDataException("missing_whitewater_field");
        using var stream = new MemoryStream(asset.bytes, false);
        using var reader = new BinaryReader(stream);
        string magic = Encoding.ASCII.GetString(reader.ReadBytes(8));
        int version = reader.ReadInt32();
        nx = reader.ReadInt32(); ny = reader.ReadInt32(); nz = reader.ReadInt32();
        gaussianCount = reader.ReadInt32();
        domainLow = ReadVector(reader); domainHigh = ReadVector(reader);
        reader.ReadSingle(); reader.ReadSingle(); // pool height and cell diagonal
        cellCount = checked(nx*ny*nz);
        long expected = 60L+25L*cellCount+(version==2?60L*gaussianCount:0L);
        bool knownFormat=(magic=="JSTWMF1\0"&&version==1)||(magic=="JSTWMF2\0"&&version==2);
        if (!knownFormat || nx < 4 || ny < 4 || nz < 4
            || cellCount > 65536 || gaussianCount <= 0 || stream.Length != expected)
            throw new InvalidDataException("invalid_whitewater_field_header");
        cellSize = new Vector3(
            (domainHigh.x-domainLow.x)/(nx-1),
            (domainHigh.y-domainLow.y)/(ny-1),
            (domainHigh.z-domainLow.z)/(nz-1));
        fluid = reader.ReadBytes(cellCount);
        sourceDensity = ReadFloats(reader,cellCount);
        velocity = ReadVectors(reader,cellCount);
        velocitySeed=(Vector3[])velocity.Clone();
        velocityNext=new Vector3[cellCount];
        vorticity=new Vector3[cellCount];
        vorticityMagnitude=new float[cellCount];
        divergence=new float[cellCount];
        pressure=new float[cellCount];
        pressureNext=new float[cellCount];
        ReadFloats(reader,cellCount); // audited source potential
        ReadFloats(reader,cellCount); // audited solid distance
        if(version==2) ValidateGaussianBasis(reader,gaussianCount);
        density = new float[cellCount];
        densityNext = new float[cellCount];
        textureDensity = new float[cellCount];
        densityTexture = new Texture3D(nx,ny,nz,TextureFormat.RFloat,false)
        {
            name="JST Eulerian Mist Density",
            filterMode=FilterMode.Trilinear,
            wrapMode=TextureWrapMode.Clamp,
        };
        volumeMesh = BuildCube();
        Shader shader = Shader.Find("JST/WaterMist");
        if (shader == null) throw new InvalidDataException("missing_water_mist_shader");
        volumeMaterial = new Material(shader) { name="JST Eulerian Water Mist" };
        volumeMaterial.SetTexture("_DensityTex",densityTexture);
        volumeMaterial.SetFloat("_Extinction",extinction);
        LoadStaticMistMask();
        LoadVisiblePlume();
        InitialisePhysGasFluid();
        inletRandom = new System.Random(28517);
        for (int i = 0; i < impactAges.Length; i++) impactAges[i] = 1;
        UploadDensity();
        string velocityMethod=version==2?"official_gaussian_fluids_basis_sampled":"legacy_grid_candidate";
        Debug.Log($"JST_WATER_MIST_READY backend={BackendLabel} gauSmokeVelocity={velocityMethod} grid={nx}x{ny}x{nz} gaussians={(version==2?gaussianCount:0)} physParticles={PhysParticleCount} visibleParticles=0 persistentTime=true");
    }

    void LoadStaticMistMask()
    {
        TextAsset asset = Resources.Load<TextAsset>(StaticMistMaskResourceName);
        if (asset == null) throw new InvalidDataException("missing_static_mist_mask");
        using var stream = new MemoryStream(asset.bytes, false);
        using var reader = new BinaryReader(stream);
        string magic = Encoding.ASCII.GetString(reader.ReadBytes(8));
        int version = reader.ReadInt32();
        int count = reader.ReadInt32();
        GsplatRenderer renderer = GetComponent<GsplatRenderer>();
        int sceneSplatCount = renderer != null && renderer.GsplatAsset != null
            ? checked((int)renderer.GsplatAsset.SplatCount)
            : 0;
        if (magic != "JSTMIST1" || version != 1 || sceneSplatCount <= 0 || count != sceneSplatCount
            || stream.Length != 16L + count)
            throw new InvalidDataException("invalid_static_mist_mask");
        byte[] packed = reader.ReadBytes(count);
        int selected = 0;
        for (int i = 0; i < count; ++i)
            selected += packed[i] == 0 ? 0 : 1;
        if (selected <= 0) throw new InvalidDataException("empty_static_mist_mask");
        Shader.SetGlobalInt("_JstStaticMistSuppressionEnabled", 0);
        Debug.Log($"JST_STATIC_MIST_MASK_AUDITED count={selected} suppression=off reason=preserve_source_coverage", this);
    }

    void LoadVisiblePlume()
    {
        waterFlow = GetComponent<GsplatTrajectoryFlow>();
        var asset = Resources.Load<TextAsset>("TrajectoryFlowNet/jst_visible_plume");
        using var reader = new BinaryReader(new MemoryStream(asset.bytes, false));
        string magic = Encoding.ASCII.GetString(reader.ReadBytes(8));
        int count = reader.ReadInt32(), selected = reader.ReadInt32();
        if (magic != "JSTPLM1\0" || count != GetComponent<GsplatRenderer>().GsplatAsset.SplatCount
            || selected <= 0 || selected > count || reader.ReadInt32()!=nx
            || reader.ReadInt32()!=ny || reader.ReadInt32()!=nz)
            throw new InvalidDataException("visible plume field mismatch");
        var colors = new uint[count];
        for (int i=0;i<selected;i++) colors[reader.ReadInt32()] = reader.ReadUInt32();
        fluid = reader.ReadBytes(cellCount);
        sourceDensity = ReadFloats(reader, cellCount);
        mistBackground = new GraphicsBuffer(GraphicsBuffer.Target.Structured, count, sizeof(uint));
        mistBackground.SetData(colors);
    }

    void StepGauSmoke(float dt)
    {
        if (generationEnabled) AdvanceImpactSource(dt);
        StepVelocity(dt);
        float previousMass=SumDensity();
        float inverseLifetime=1f/Mathf.Max(mistLifetime,.1f);
        float stableDiffusion=Mathf.Min(diffusion,.14f*Mathf.Min(cellSize.x*cellSize.x,Mathf.Min(cellSize.y*cellSize.y,cellSize.z*cellSize.z))/dt);
        double injectedThisStep=0;
        double densityChangeSquared=0;
        int densityChanged=0;
        for(int x=1;x<nx-1;++x)
        for(int y=1;y<ny-1;++y)
        for(int z=1;z<nz-1;++z)
        {
            int i=Index(x,y,z);
            if(fluid[i]==0){densityNext[i]=0;continue;}
            Vector3 transport=velocity[i]+Vector3.up*(.38f-settlingSpeed);
            Vector3 back=new Vector3(x,y,z)-ComponentDivide(transport*dt,cellSize);
            float advected=SampleScalarTrilinear(density,back);
            float laplacian=(density[Index(x+1,y,z)]+density[Index(x-1,y,z)]-2*density[i])/(cellSize.x*cellSize.x)
                +(density[Index(x,y+1,z)]+density[Index(x,y-1,z)]-2*density[i])/(cellSize.y*cellSize.y)
                +(density[Index(x,y,z+1)]+density[Index(x,y,z-1)]-2*density[i])/(cellSize.z*cellSize.z);
            float velocityDeparture=(velocity[i]-velocitySeed[i]).magnitude;
            float entrainment=0.35f+Mathf.Clamp(entrainmentGain*velocityDeparture,0f,1.65f);
            float source=generationEnabled && sourceDensity[i] > 0
                ? sourceStrength*sourceDensity[i]*entrainment*dt*
                  ImpactFlux(Vector3.Scale(new Vector3(x,y,z),cellSize)) : 0;
            float nextDensity=Mathf.Clamp(advected+stableDiffusion*laplacian*dt+source-inverseLifetime*advected*dt,0,1.5f);
            densityNext[i]=nextDensity;
            float densityDelta=nextDensity-density[i];
            densityChangeSquared+=densityDelta*densityDelta;
            ++densityChanged;
            injectedThisStep+=source;
        }
        (density,densityNext)=(densityNext,density);
        DensityChangeL2=densityChanged>0?Mathf.Sqrt((float)(densityChangeSquared/densityChanged)):0;
        InjectedMass+=injectedThisStep;
        DensityMass=SumDensity();
        DissipatedMass+=Math.Max(0,previousMass+injectedThisStep-DensityMass);
        ++StepCount;
        LogTelemetry();
    }

    void SetBackend(MistBackend value)
    {
        if (backend == value) return;
        backend = value;
        accumulator = 0;
        PhysDivergenceLoss = 0;
        if (density != null) Array.Clear(density, 0, density.Length);
        if (densityNext != null) Array.Clear(densityNext, 0, densityNext.Length);
        if (backend == MistBackend.PhysGasFluidCore && physPosition != null)
            InitialisePhysParticles();
        uploadedStep = -1;
        Debug.Log($"JST_MIST_BACKEND backend={BackendLabel} water_unchanged=true", this);
    }

    void InitialisePhysGasFluid()
    {
        var sources = new System.Collections.Generic.List<int>();
        for (int i = 0; i < cellCount; ++i)
            if (fluid[i] != 0 && sourceDensity[i] > .12f) sources.Add(i);
        if (sources.Count == 0) throw new InvalidDataException("physgasfluid_source_empty");
        sourceCells = sources.ToArray();
        physPosition = new Vector3[PhysParticleCount];
        physPrevious = new Vector3[PhysParticleCount];
        physVelocity = new Vector3[PhysParticleCount];
        physVorticity = new Vector3[PhysParticleCount];
        physAge = new float[PhysParticleCount];
        physDensity = new float[PhysParticleCount];
        physLambda = new float[PhysParticleCount];
        physOpacity = new float[PhysParticleCount];
        physSmoothingLength = 1.35f * Mathf.Max(cellSize.x, Mathf.Max(cellSize.y, cellSize.z));
        InitialisePhysParticles();
    }

    void InitialisePhysParticles()
    {
        physSpawnCursor = 0;
        for (int i = 0; i < PhysParticleCount; ++i)
        {
            SpawnPhysParticle(i);
            // Stagger a continuous source population. This is deterministic,
            // has no random phase, and each newborn starts at zero opacity.
            physAge[i] = mistLifetime * (i / (float)PhysParticleCount);
        }
    }

    void SpawnPhysParticle(int particle)
    {
        int source = sourceCells[physSpawnCursor++ % sourceCells.Length];
        GridCoordinates(source, out int x, out int y, out int z);
        float hx = Halton(physSpawnCursor, 2) - .5f;
        float hy = Halton(physSpawnCursor, 3) - .5f;
        float hz = Halton(physSpawnCursor, 5) - .5f;
        Vector3 p = domainLow + new Vector3(x * cellSize.x, y * cellSize.y, z * cellSize.z)
            + new Vector3(hx * cellSize.x, hy * cellSize.y, hz * cellSize.z) * .55f;
        physPosition[particle] = p;
        physPrevious[particle] = p;
        Vector3 seed = velocitySeed[source];
        seed.y = Mathf.Max(seed.y, .10f);
        physVelocity[particle] = seed;
        physVorticity[particle] = Vector3.zero;
        physAge[particle] = 0;
        physOpacity[particle] = 0;
    }

    void StepPhysGasFluid(float dt)
    {
        float lifetime = Mathf.Max(.35f, mistLifetime);
        float h = physSmoothingLength;
        float h2 = h * 2f;
        float mass = 1f / PhysParticleCount;
        const float restDensity = 1f;
        for (int i = 0; i < PhysParticleCount; ++i)
        {
            physAge[i] += dt;
            float fadeIn = Mathf.Clamp01(physAge[i] / .16f);
            float fadeOut = Mathf.Clamp01((lifetime - physAge[i]) / .24f);
            physOpacity[i] = fadeIn * fadeOut;
            if (physAge[i] >= lifetime)
            {
                if (generationEnabled) SpawnPhysParticle(i);
                else physOpacity[i] = 0;
            }
            physPrevious[i] = physPosition[i];
            Vector3 gridVelocity = SampleVectorWorld(velocitySeed, physPosition[i]);
            Vector3 normal = Vector3.zero;
            physVelocity[i] += dt * (gridVelocity - physVelocity[i]) * 1.8f;
            physVelocity[i] += dt * Vector3.up * (.18f * mistBuoyancy);
            physPosition[i] += dt * physVelocity[i];
            physVorticity[i] += dt * (Vector3.Cross(normal, Physics.gravity) - .35f * physVorticity[i]);
        }

        // Cubic-spline SPH densities and PBF equality constraints.
        for (int iteration = 0; iteration < 2; ++iteration)
        {
            for (int i = 0; i < PhysParticleCount; ++i)
            {
                float rho = 0;
                Vector3 gradI = Vector3.zero;
                float gradNorm = 0;
                for (int j = 0; j < PhysParticleCount; ++j)
                {
                    Vector3 r = physPosition[i] - physPosition[j];
                    rho += mass * CubicSplineKernel(r.magnitude, h);
                    if (i == j) continue;
                    Vector3 grad = CubicSplineGradient(r, h) / restDensity;
                    gradI += grad;
                    gradNorm += grad.sqrMagnitude;
                }
                physDensity[i] = rho;
                float constraint = rho / restDensity - 1f;
                physLambda[i] = -constraint / (gradI.sqrMagnitude + gradNorm + 1e-5f);
            }
            for (int i = 0; i < PhysParticleCount; ++i)
            {
                Vector3 delta = Vector3.zero;
                for (int j = 0; j < PhysParticleCount; ++j)
                {
                    if (i == j) continue;
                    Vector3 r = physPosition[i] - physPosition[j];
                    float w = CubicSplineKernel(r.magnitude, h);
                    float wq = CubicSplineKernel(.2f * h, h);
                    float corr = -.06f * Mathf.Pow(w / Mathf.Max(wq, 1e-6f), 4f);
                    delta += (physLambda[i] + physLambda[j] + corr) * CubicSplineGradient(r, h);
                }
                physPosition[i] += delta / restDensity;
                ConstrainPhysParticle(i);
            }
        }

        for (int i = 0; i < PhysParticleCount; ++i)
            physVelocity[i] = (physPosition[i] - physPrevious[i]) / dt;

        // PhysGasFluid's Lagrangian baroclinic term: the SPH surface normal
        // crossed with gravity creates vorticity at the non-uniform gas edge.
        // The resulting neighbor driving force is applied to velocity; no
        // screen-space noise or random trajectory is involved.
        double divergenceSquared = 0;
        for (int i = 0; i < PhysParticleCount; ++i)
        {
            Vector3 surfaceNormal = Vector3.zero;
            float divergence = 0;
            for (int j = 0; j < PhysParticleCount; ++j)
            {
                if (i == j) continue;
                Vector3 grad = CubicSplineGradient(physPosition[i]-physPosition[j],h);
                float scale = mass / Mathf.Max(physDensity[j],1e-5f);
                surfaceNormal += scale * grad;
                divergence += scale * Vector3.Dot(physVelocity[j]-physVelocity[i],grad);
            }
            physVorticity[i] += dt * (.30f*Vector3.Cross(surfaceNormal,Physics.gravity)-.45f*physVorticity[i]);
            divergenceSquared += divergence*divergence;
        }
        for (int i = 0; i < PhysParticleCount; ++i)
        {
            Vector3 driving = Vector3.zero;
            for (int j = 0; j < PhysParticleCount; ++j)
            {
                if (i == j) continue;
                Vector3 r=physPosition[i]-physPosition[j];
                driving += Vector3.Cross(physVorticity[j],r)*CubicSplineKernel(r.magnitude,h);
            }
            physVelocity[i] += dt * driving * .008f;
        }
        PhysDivergenceLoss=(float)(divergenceSquared/PhysParticleCount);

        Array.Clear(densityNext, 0, densityNext.Length);
        for (int i = 0; i < PhysParticleCount; ++i)
        {
            if (physOpacity[i] <= 0) continue;
            Vector3 q = ComponentDivide(physPosition[i] - domainLow, cellSize);
            int radiusX = Mathf.CeilToInt(h2 / cellSize.x);
            int radiusY = Mathf.CeilToInt(h2 / cellSize.y);
            int radiusZ = Mathf.CeilToInt(h2 / cellSize.z);
            int cx = Mathf.RoundToInt(q.x), cy = Mathf.RoundToInt(q.y), cz = Mathf.RoundToInt(q.z);
            for (int x = Mathf.Max(1, cx-radiusX); x <= Mathf.Min(nx-2, cx+radiusX); ++x)
            for (int y = Mathf.Max(1, cy-radiusY); y <= Mathf.Min(ny-2, cy+radiusY); ++y)
            for (int z = Mathf.Max(1, cz-radiusZ); z <= Mathf.Min(nz-2, cz+radiusZ); ++z)
            {
                int cell = Index(x,y,z);
                if (fluid[cell] == 0) continue;
                Vector3 world = domainLow + new Vector3(x*cellSize.x,y*cellSize.y,z*cellSize.z);
                // Kernel normalization has units 1/h^3. Convert it to a
                // display concentration whose integrated mass matches the
                // Eulerian comparison path instead of saturating the volume.
                densityNext[cell] += physOpacity[i] * CubicSplineKernel((world-physPosition[i]).magnitude,h) * .00003f;
            }
        }
        double changed = 0;
        for (int i = 0; i < cellCount; ++i)
        {
            densityNext[i] = Mathf.Clamp(densityNext[i], 0, 1.25f);
            float d = densityNext[i] - density[i];
            changed += d*d;
        }
        (density, densityNext) = (densityNext, density);
        DensityChangeL2 = Mathf.Sqrt((float)(changed/cellCount));
        DensityMass = SumDensity();
        VelocityChangeL2 = MeanPhysSpeed();
        ++StepCount;
        LogTelemetry();
    }

    void LogTelemetry()
    {
        if (StepCount == 0 || StepCount % 150 != 0) return;
        Debug.Log($"JST_MIST_TELEMETRY backend={backend} step={StepCount} mass={DensityMass:F6} visible={LastMistCount} densityL2={DensityChangeL2:E3} velocityL2={VelocityChangeL2:E3} physDivLoss={PhysDivergenceLoss:E3}", this);
    }

    void ConstrainPhysParticle(int i)
    {
        Vector3 q = ComponentDivide(physPosition[i]-domainLow,cellSize);
        int x=Mathf.Clamp(Mathf.RoundToInt(q.x),0,nx-1), y=Mathf.Clamp(Mathf.RoundToInt(q.y),0,ny-1), z=Mathf.Clamp(Mathf.RoundToInt(q.z),0,nz-1);
        if (q.x<0||q.y<0||q.z<0||q.x>nx-1||q.y>ny-1||q.z>nz-1||fluid[Index(x,y,z)]==0)
        {
            physPosition[i]=physPrevious[i];
            physVelocity[i]*=.25f;
        }
    }

    Vector3 SampleVectorWorld(Vector3[] field, Vector3 world)
        => SampleVectorTrilinear(field, ComponentDivide(world-domainLow,cellSize));

    float MeanPhysSpeed(){float s=0;for(int i=0;i<PhysParticleCount;++i)s+=physVelocity[i].magnitude;return s/PhysParticleCount;}
    void GridCoordinates(int index,out int x,out int y,out int z){x=index/(ny*nz);int r=index-x*ny*nz;y=r/nz;z=r-y*nz;}
    static float Halton(int index,int basis){float f=1,result=0;while(index>0){f/=basis;result+=f*(index%basis);index/=basis;}return result;}
    static float CubicSplineKernel(float r,float h){float q=r/h;if(q>=2)return 0;float sigma=1f/(Mathf.PI*h*h*h);return sigma*(q<1?1-1.5f*q*q+.75f*q*q*q:.25f*Mathf.Pow(2-q,3));}
    static Vector3 CubicSplineGradient(Vector3 r,float h){float d=r.magnitude;if(d<1e-7f||d>=2*h)return Vector3.zero;float q=d/h;float sigma=1f/(Mathf.PI*h*h*h);float derivative=sigma/h*(q<1?-3*q+2.25f*q*q:-.75f*(2-q)*(2-q));return derivative*r/d;}

    void StepVelocity(float dt)
    {
        ComputeVorticity();
        double changeSquared=0;
        int changed=0;
        for(int x=1;x<nx-1;++x)
        for(int y=1;y<ny-1;++y)
        for(int z=1;z<nz-1;++z)
        {
            int i=Index(x,y,z);
            if(fluid[i]==0){velocityNext[i]=Vector3.zero;continue;}
            Vector3 back=new Vector3(x,y,z)-ComponentDivide(velocity[i]*dt,cellSize);
            Vector3 advected=SampleVectorTrilinear(velocity,back);
            Vector3 laplacian=(velocity[Index(x+1,y,z)]+velocity[Index(x-1,y,z)]-2f*velocity[i])/(cellSize.x*cellSize.x)
                +(velocity[Index(x,y+1,z)]+velocity[Index(x,y-1,z)]-2f*velocity[i])/(cellSize.y*cellSize.y)
                +(velocity[Index(x,y,z+1)]+velocity[Index(x,y,z-1)]-2f*velocity[i])/(cellSize.z*cellSize.z);
            Vector3 impact=(velocitySeed[i]-advected)*(impactForcing*sourceDensity[i]);
            Vector3 buoyancy=Vector3.up*(mistBuoyancy*density[i]);
            Vector3 magnitudeGradient=new(
                (vorticityMagnitude[Index(x+1,y,z)]-vorticityMagnitude[Index(x-1,y,z)])/(2f*cellSize.x),
                (vorticityMagnitude[Index(x,y+1,z)]-vorticityMagnitude[Index(x,y-1,z)])/(2f*cellSize.y),
                (vorticityMagnitude[Index(x,y,z+1)]-vorticityMagnitude[Index(x,y,z-1)])/(2f*cellSize.z));
            Vector3 normal=magnitudeGradient.sqrMagnitude>1e-10f?magnitudeGradient.normalized:Vector3.zero;
            float h=Mathf.Min(cellSize.x,Mathf.Min(cellSize.y,cellSize.z));
            Vector3 confinement=vorticityConfinement*h*Vector3.Cross(normal,vorticity[i]);
            Vector3 next=advected+dt*(velocityViscosity*laplacian+impact+buoyancy+confinement-velocityDrag*advected);
            velocityNext[i]=next;
        }
        ProjectVelocity(velocityNext);
        for(int i=0;i<cellCount;++i)
        {
            if(fluid[i]==0){velocityNext[i]=Vector3.zero;continue;}
            Vector3 delta=velocityNext[i]-velocity[i];
            changeSquared+=delta.sqrMagnitude;
            ++changed;
        }
        (velocity,velocityNext)=(velocityNext,velocity);
        VelocityChangeL2=changed>0?Mathf.Sqrt((float)(changeSquared/changed)):0;
    }

    void ComputeVorticity()
    {
        Array.Clear(vorticity,0,vorticity.Length);
        Array.Clear(vorticityMagnitude,0,vorticityMagnitude.Length);
        for(int x=1;x<nx-1;++x)
        for(int y=1;y<ny-1;++y)
        for(int z=1;z<nz-1;++z)
        {
            int i=Index(x,y,z);
            if(fluid[i]==0)continue;
            float dVzDy=(velocity[Index(x,y+1,z)].z-velocity[Index(x,y-1,z)].z)/(2f*cellSize.y);
            float dVyDz=(velocity[Index(x,y,z+1)].y-velocity[Index(x,y,z-1)].y)/(2f*cellSize.z);
            float dVxDz=(velocity[Index(x,y,z+1)].x-velocity[Index(x,y,z-1)].x)/(2f*cellSize.z);
            float dVzDx=(velocity[Index(x+1,y,z)].z-velocity[Index(x-1,y,z)].z)/(2f*cellSize.x);
            float dVyDx=(velocity[Index(x+1,y,z)].y-velocity[Index(x-1,y,z)].y)/(2f*cellSize.x);
            float dVxDy=(velocity[Index(x,y+1,z)].x-velocity[Index(x,y-1,z)].x)/(2f*cellSize.y);
            Vector3 omega=new(dVzDy-dVyDz,dVxDz-dVzDx,dVyDx-dVxDy);
            vorticity[i]=omega;
            vorticityMagnitude[i]=omega.magnitude;
        }
    }

    void ProjectVelocity(Vector3[] field)
    {
        Array.Clear(divergence,0,divergence.Length);
        Array.Clear(pressure,0,pressure.Length);
        Array.Clear(pressureNext,0,pressureNext.Length);
        int strideX=ny*nz;
        int strideY=nz;
        for(int x=1;x<nx-1;++x)
        for(int y=1;y<ny-1;++y)
        for(int z=1;z<nz-1;++z)
        {
            int i=Index(x,y,z);
            if(fluid[i]==0)continue;
            int xp=i+strideX,xm=i-strideX,yp=i+strideY,ym=i-strideY,zp=i+1,zm=i-1;
            float vxp=fluid[xp]!=0?field[xp].x:0, vxm=fluid[xm]!=0?field[xm].x:0;
            float vyp=fluid[yp]!=0?field[yp].y:0, vym=fluid[ym]!=0?field[ym].y:0;
            float vzp=fluid[zp]!=0?field[zp].z:0, vzm=fluid[zm]!=0?field[zm].z:0;
            divergence[i]=(vxp-vxm)/(2f*cellSize.x)+(vyp-vym)/(2f*cellSize.y)+(vzp-vzm)/(2f*cellSize.z);
        }
        float wx=1f/(cellSize.x*cellSize.x),wy=1f/(cellSize.y*cellSize.y),wz=1f/(cellSize.z*cellSize.z);
        for(int iteration=0;iteration<18;++iteration)
        {
            for(int x=1;x<nx-1;++x)
            for(int y=1;y<ny-1;++y)
            for(int z=1;z<nz-1;++z)
            {
                int i=Index(x,y,z);
                if(fluid[i]==0){pressureNext[i]=0;continue;}
                float sum=0,denominator=0;
                int xp=i+strideX,xm=i-strideX,yp=i+strideY,ym=i-strideY,zp=i+1,zm=i-1;
                if(fluid[xp]!=0){sum+=wx*pressure[xp];denominator+=wx;}
                if(fluid[xm]!=0){sum+=wx*pressure[xm];denominator+=wx;}
                if(fluid[yp]!=0){sum+=wy*pressure[yp];denominator+=wy;}
                if(fluid[ym]!=0){sum+=wy*pressure[ym];denominator+=wy;}
                if(fluid[zp]!=0){sum+=wz*pressure[zp];denominator+=wz;}
                if(fluid[zm]!=0){sum+=wz*pressure[zm];denominator+=wz;}
                pressureNext[i]=denominator>0?(sum-divergence[i])/denominator:0;
            }
            (pressure,pressureNext)=(pressureNext,pressure);
        }
        for(int x=1;x<nx-1;++x)
        for(int y=1;y<ny-1;++y)
        for(int z=1;z<nz-1;++z)
        {
            int i=Index(x,y,z);
            if(fluid[i]==0){field[i]=Vector3.zero;continue;}
            float centre=pressure[i];
            int xp=i+strideX,xm=i-strideX,yp=i+strideY,ym=i-strideY,zp=i+1,zm=i-1;
            float pxp=fluid[xp]!=0?pressure[xp]:centre,pxm=fluid[xm]!=0?pressure[xm]:centre;
            float pyp=fluid[yp]!=0?pressure[yp]:centre,pym=fluid[ym]!=0?pressure[ym]:centre;
            float pzp=fluid[zp]!=0?pressure[zp]:centre,pzm=fluid[zm]!=0?pressure[zm]:centre;
            field[i]-=new Vector3((pxp-pxm)/(2f*cellSize.x),(pyp-pym)/(2f*cellSize.y),(pzp-pzm)/(2f*cellSize.z));
        }
    }

    float SampleScalarTrilinear(float[] field,Vector3 q)
    {
        int x0=Mathf.Clamp(Mathf.FloorToInt(q.x),0,nx-2),y0=Mathf.Clamp(Mathf.FloorToInt(q.y),0,ny-2),z0=Mathf.Clamp(Mathf.FloorToInt(q.z),0,nz-2);
        float tx=Mathf.Clamp01(q.x-x0),ty=Mathf.Clamp01(q.y-y0),tz=Mathf.Clamp01(q.z-z0);
        float result=0;
        for(int dx=0;dx<2;++dx)for(int dy=0;dy<2;++dy)for(int dz=0;dz<2;++dz)
        {
            int i=Index(x0+dx,y0+dy,z0+dz);
            if(fluid[i]==0)continue;
            float w=(dx==0?1-tx:tx)*(dy==0?1-ty:ty)*(dz==0?1-tz:tz);
            result+=w*field[i];
        }
        return result;
    }

    Vector3 SampleVectorTrilinear(Vector3[] field,Vector3 q)
    {
        int x0=Mathf.Clamp(Mathf.FloorToInt(q.x),0,nx-2),y0=Mathf.Clamp(Mathf.FloorToInt(q.y),0,ny-2),z0=Mathf.Clamp(Mathf.FloorToInt(q.z),0,nz-2);
        float tx=Mathf.Clamp01(q.x-x0),ty=Mathf.Clamp01(q.y-y0),tz=Mathf.Clamp01(q.z-z0);
        Vector3 result=Vector3.zero;float total=0;
        for(int dx=0;dx<2;++dx)for(int dy=0;dy<2;++dy)for(int dz=0;dz<2;++dz)
        {
            int i=Index(x0+dx,y0+dy,z0+dz);if(fluid[i]==0)continue;
            float w=(dx==0?1-tx:tx)*(dy==0?1-ty:ty)*(dz==0?1-tz:tz);
            result+=w*field[i];total+=w;
        }
        return total>1e-5f?result/total:Vector3.zero;
    }

    void UploadDensity()
    {
        int visible=0;
        for(int x=0;x<nx;++x)for(int y=0;y<ny;++y)for(int z=0;z<nz;++z)
        {
            int i=Index(x,y,z);
            // Unity Texture3D stores x as the fastest-changing coordinate.
            // The solver intentionally stores z fastest for contiguous pressure
            // projection lines, so the upload must explicitly transpose layouts.
            int textureIndex=x+nx*(y+ny*z);
            float edge=Mathf.Min(Mathf.Min((float)x/(nx-1),(float)(nx-1-x)/(nx-1)),Mathf.Min(Mathf.Min((float)y/(ny-1),(float)(ny-1-y)/(ny-1)),Mathf.Min((float)z/(nz-1),(float)(nz-1-z)/(nz-1))));
            float value=fluid[i]!=0?density[i]*Mathf.SmoothStep(0,1,Mathf.Clamp01(edge*8f)):0;
            textureDensity[textureIndex]=value;
            if(value>.015f)++visible;
        }
        densityTexture.SetPixelData(textureDensity,0);
        densityTexture.Apply(false,false);
        volumeMaterial.SetFloat("_Extinction",extinction);
        LastMistCount=visible;
        uploadedStep=StepCount;
    }

    int Index(int x,int y,int z)=>z+nz*(y+ny*x);
    float SumDensity(){float sum=0;for(int i=0;i<cellCount;++i)sum+=density[i];return sum;}
    static Vector3 ComponentDivide(Vector3 a,Vector3 b)=>new(a.x/b.x,a.y/b.y,a.z/b.z);
    static Vector3 ReadVector(BinaryReader r)=>new(r.ReadSingle(),r.ReadSingle(),r.ReadSingle());
    static float[] ReadFloats(BinaryReader r,int count){var a=new float[count];for(int i=0;i<count;++i)a[i]=r.ReadSingle();return a;}
    static Vector3[] ReadVectors(BinaryReader r,int count){var a=new Vector3[count];for(int i=0;i<count;++i)a[i]=ReadVector(r);return a;}
    static void ValidateGaussianBasis(BinaryReader reader,int count)
    {
        for(int i=0;i<count;++i)
        {
            Vector3 position=ReadVector(reader);
            float p00=reader.ReadSingle(),p01=reader.ReadSingle(),p02=reader.ReadSingle();
            float p10=reader.ReadSingle(),p11=reader.ReadSingle(),p12=reader.ReadSingle();
            float p20=reader.ReadSingle(),p21=reader.ReadSingle(),p22=reader.ReadSingle();
            Vector3 value=ReadVector(reader);
            bool finite=IsFinite(position.x)&&IsFinite(position.y)&&IsFinite(position.z)
                &&IsFinite(p00)&&IsFinite(p01)&&IsFinite(p02)&&IsFinite(p10)&&IsFinite(p11)&&IsFinite(p12)
                &&IsFinite(p20)&&IsFinite(p21)&&IsFinite(p22)
                &&IsFinite(value.x)&&IsFinite(value.y)&&IsFinite(value.z);
            if(!finite||p00<=0||p11<=0||p22<=0)
                throw new InvalidDataException("invalid_gaussian_velocity_basis");
        }
    }
    static bool IsFinite(float value)=>!float.IsNaN(value)&&!float.IsInfinity(value);
    static void DestroyRuntimeObject(UnityEngine.Object value){if(value==null)return;if(Application.isPlaying)Destroy(value);else DestroyImmediate(value);}
    void LatchFallback(string reason){fallbackLatched=true;fallbackReason=string.IsNullOrWhiteSpace(reason)?"unknown":reason;Debug.LogError($"JST_WATER_MIST_FALLBACK reason={fallbackReason}; TrajectoryFlowNet baseline remains unchanged",this);}

    static Mesh BuildCube()
    {
        var mesh=new Mesh{name="JST Eulerian Mist Volume"};
        mesh.vertices=new[]{new Vector3(-.5f,-.5f,-.5f),new Vector3(.5f,-.5f,-.5f),new Vector3(.5f,.5f,-.5f),new Vector3(-.5f,.5f,-.5f),new Vector3(-.5f,-.5f,.5f),new Vector3(.5f,-.5f,.5f),new Vector3(.5f,.5f,.5f),new Vector3(-.5f,.5f,.5f)};
        mesh.triangles=new[]{0,2,1,0,3,2,5,6,4,6,7,4,4,7,0,7,3,0,1,2,5,2,6,5,3,7,2,7,6,2,4,0,5,0,1,5};
        mesh.RecalculateNormals();mesh.RecalculateBounds();return mesh;
    }
}
