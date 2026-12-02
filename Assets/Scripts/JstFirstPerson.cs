using UnityEngine;

[ExecuteAlways]
public sealed class JstFirstPerson : MonoBehaviour
{
    [SerializeField] private float moveSpeed = 4.5f;
    [SerializeField] private float lookSpeed = 2.2f;
    [SerializeField] private float zoomSpeed = 8f;
    [SerializeField] private float minFieldOfView = 45f;
    [SerializeField] private float maxFieldOfView = 100f;
    [SerializeField] private bool translationEnabled;
    private float pitch;
    private float yaw;
    private bool wasDragging;
    private Vector3 lastMousePosition;
    private Camera playerCamera;

    private static float SignedAngle(float degrees)
    {
        return degrees > 180f ? degrees - 360f : degrees;
    }

    private void OnEnable()
    {
        yaw = SignedAngle(transform.eulerAngles.y);
        playerCamera = GetComponentInChildren<Camera>();
        pitch = playerCamera != null
            ? SignedAngle(playerCamera.transform.localEulerAngles.x)
            : 0f;
        wasDragging = false;
    }

    public void SetTranslationEnabled(bool enabled)
    {
        translationEnabled = enabled;
    }

    private void Update()
    {
        if (!Application.isPlaying)
            return;

        float dt = Time.deltaTime;
        if (translationEnabled)
        {
            Vector3 move = (transform.forward * Input.GetAxisRaw("Vertical") + transform.right * Input.GetAxisRaw("Horizontal")).normalized;
            transform.position += move * moveSpeed * dt;
        }
        bool dragWorld = Input.GetMouseButton(0);
        bool lookAround = Input.GetMouseButton(1);
        if (dragWorld || lookAround)
        {
            Vector3 mousePosition = Input.mousePosition;
            if (!wasDragging)
            {
                lastMousePosition = mousePosition;
                wasDragging = true;
            }
            else
            {
                Vector3 delta = mousePosition - lastMousePosition;
                lastMousePosition = mousePosition;
                float degreesPerPixel = lookSpeed * 0.1f;
                yaw -= delta.x * degreesPerPixel;
                pitch = Mathf.Clamp(pitch + delta.y * degreesPerPixel, -80f, 80f);
                transform.rotation = Quaternion.Euler(0f, yaw, 0f);
                Camera cam = GetComponentInChildren<Camera>();
                if (cam != null)
                    cam.transform.localRotation = Quaternion.Euler(pitch, 0f, 0f);
            }
        }
        else
        {
            // No smoothed Input axis is retained after release, so the view cannot drift.
            wasDragging = false;
        }

        Camera activeCamera = GetComponentInChildren<Camera>();
        float scroll = Input.mouseScrollDelta.y;
        if (activeCamera != null && !Mathf.Approximately(scroll, 0f))
        {
            activeCamera.fieldOfView = Mathf.Clamp(
                activeCamera.fieldOfView - scroll * zoomSpeed,
                minFieldOfView,
                maxFieldOfView);
        }
    }

    private void LateUpdate()
    {
        if (playerCamera == null)
            playerCamera = GetComponentInChildren<Camera>();
        if (playerCamera == null)
            return;
        playerCamera.ResetProjectionMatrix();
    }
}
