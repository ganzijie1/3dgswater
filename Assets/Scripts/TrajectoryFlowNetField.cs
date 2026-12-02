using System;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using UnityEngine;

public sealed class TrajectoryFlowNetField
{
    private const int Channels = 4;
    private static TrajectoryFlowNetField cached;
    private readonly int width;
    private readonly int height;
    private readonly int frames;
    private readonly float minTime;
    private readonly float maxTime;
    private readonly float[] values;

    public string AssetSha256 { get; }

    private TrajectoryFlowNetField(TextAsset asset)
    {
        byte[] bytes = asset.bytes;
        using var stream = new MemoryStream(bytes, false);
        using var reader = new BinaryReader(stream);
        string magic = Encoding.ASCII.GetString(reader.ReadBytes(8));
        if (!magic.StartsWith("TFLOWV1", StringComparison.Ordinal))
            throw new InvalidDataException("Unsupported TrajectoryFlowNet field format.");
        width = reader.ReadInt32();
        height = reader.ReadInt32();
        frames = reader.ReadInt32();
        minTime = reader.ReadSingle();
        maxTime = reader.ReadSingle();
        int valueCount = checked(width * height * frames * Channels);
        values = new float[valueCount];
        for (int index = 0; index < valueCount; index++)
            values[index] = reader.ReadSingle();
        if (stream.Position != stream.Length)
            throw new InvalidDataException("TrajectoryFlowNet field has malformed data.");
        using SHA256 sha256 = SHA256.Create();
        AssetSha256 = BitConverter.ToString(sha256.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant();
    }

    public static TrajectoryFlowNetField Load()
    {
        if (cached != null)
            return cached;
        TextAsset asset = Resources.Load<TextAsset>("TrajectoryFlowNet/cavity_velocity");
        if (asset == null)
        {
            Debug.LogError("TrajectoryFlowNet inference field is missing; JST water cannot use neural forcing.");
            return null;
        }
        try
        {
            cached = new TrajectoryFlowNetField(asset);
            Debug.Log($"TrajectoryFlowNet Net1+Net2 field loaded: {cached.frames} frames, " +
                      $"{cached.width}x{cached.height}, SHA256={cached.AssetSha256}");
            return cached;
        }
        catch (Exception exception)
        {
            Debug.LogException(exception);
            return null;
        }
    }

    public void Sample(float normalizedX, float normalizedY, float sceneTime,
        out Vector2 flowVelocity, out Vector2 trajectoryVelocity)
    {
        float x = Mathf.Clamp01(normalizedX) * (width - 1);
        float y = Mathf.Clamp01(normalizedY) * (height - 1);
        int x0 = Mathf.FloorToInt(x);
        int y0 = Mathf.FloorToInt(y);
        int x1 = Mathf.Min(x0 + 1, width - 1);
        int y1 = Mathf.Min(y0 + 1, height - 1);
        float tx = x - x0;
        float ty = y - y0;
        float duration = maxTime - minTime;
        float modelTime = minTime + Mathf.Repeat(sceneTime * 0.55f, duration);
        float framePosition = (modelTime - minTime) / duration * frames;
        int frame0 = Mathf.FloorToInt(framePosition) % frames;
        int frame1 = (frame0 + 1) % frames;
        float tf = framePosition - Mathf.Floor(framePosition);
        flowVelocity = new Vector2(
            SampleChannel(frame0, frame1, x0, x1, y0, y1, tx, ty, tf, 0),
            SampleChannel(frame0, frame1, x0, x1, y0, y1, tx, ty, tf, 1));
        trajectoryVelocity = new Vector2(
            SampleChannel(frame0, frame1, x0, x1, y0, y1, tx, ty, tf, 2),
            SampleChannel(frame0, frame1, x0, x1, y0, y1, tx, ty, tf, 3));
    }

    public void SampleNearest(float normalizedX, float normalizedY, float sceneTime,
        out Vector2 flowVelocity, out Vector2 trajectoryVelocity)
    {
        SampleNearest(normalizedX, normalizedY, GetFrame(sceneTime), out flowVelocity, out trajectoryVelocity);
    }

    public int GetFrame(float sceneTime)
    {
        float duration = maxTime - minTime;
        float modelTime = minTime + Mathf.Repeat(sceneTime * 0.55f, duration);
        return Mathf.Clamp(Mathf.RoundToInt((modelTime - minTime) / duration * (frames - 1)), 0, frames - 1);
    }

    public void SampleNearest(float normalizedX, float normalizedY, int frame,
        out Vector2 flowVelocity, out Vector2 trajectoryVelocity)
    {
        int x = Mathf.Clamp(Mathf.RoundToInt(normalizedX * (width - 1)), 0, width - 1);
        int y = Mathf.Clamp(Mathf.RoundToInt(normalizedY * (height - 1)), 0, height - 1);
        frame = Mathf.Clamp(frame, 0, frames - 1);
        int index = (((frame * height + y) * width + x) * Channels);
        flowVelocity = new Vector2(values[index], values[index + 1]);
        trajectoryVelocity = new Vector2(values[index + 2], values[index + 3]);
    }

    private float SampleChannel(int frame0, int frame1, int x0, int x1, int y0, int y1,
        float tx, float ty, float tf, int channel)
    {
        float first = Bilinear(frame0, x0, x1, y0, y1, tx, ty, channel);
        float second = Bilinear(frame1, x0, x1, y0, y1, tx, ty, channel);
        return Mathf.Lerp(first, second, tf);
    }

    private float Bilinear(int frame, int x0, int x1, int y0, int y1, float tx, float ty, int channel)
    {
        float bottom = Mathf.Lerp(Read(frame, x0, y0, channel), Read(frame, x1, y0, channel), tx);
        float top = Mathf.Lerp(Read(frame, x0, y1, channel), Read(frame, x1, y1, channel), tx);
        return Mathf.Lerp(bottom, top, ty);
    }

    private float Read(int frame, int x, int y, int channel)
    {
        return values[(((frame * height + y) * width + x) * Channels) + channel];
    }
}
