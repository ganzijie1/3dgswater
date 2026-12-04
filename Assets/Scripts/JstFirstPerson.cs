using UnityEngine;

[ExecuteAlways]
[RequireComponent(typeof(CharacterController))]
public sealed class JstFirstPerson : MonoBehaviour
{
    [SerializeField] private float moveSpeed = 0.65f;
    [SerializeField] private float sprintMultiplier = 1.8f;
    [SerializeField] private float gravity = -3.9f;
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
    private CharacterController characterController;
    private float verticalVelocity;
    private bool collisionReported;

    private static float SignedAngle(float degrees)
    {
        return degrees > 180f ? degrees - 360f : degrees;
    }

    private void OnEnable()
    {
        yaw = SignedAngle(transform.eulerAngles.y);
        characterController = GetComponent<CharacterController>();
        playerCamera = GetComponentInChildren<Camera>();
        pitch = playerCamera != null
            ? SignedAngle(playerCamera.transform.localEulerAngles.x)
            : 0f;
        wasDragging = false;
        verticalVelocity = 0f;
        collisionReported = false;
    }

    public void SetTranslationEnabled(bool enabled)
    {
        translationEnabled = enabled;
    }

    public void ConfigureMovement(float speed, float sprint, float gravityAcceleration)
    {
        moveSpeed = speed;
        sprintMultiplier = sprint;
        gravity = gravityAcceleration;
    }

    private void Update()
    {
        if (!Application.isPlaying)
            return;

        float dt = Time.deltaTime;
        if (translationEnabled)
        {
            Vector3 forward = transform.forward;
            Vector3 right = transform.right;
            forward.y = 0f;
            right.y = 0f;
            forward.Normalize();
            right.Normalize();

            Vector3 move = forward * Input.GetAxisRaw("Vertical") +
                           right * Input.GetAxisRaw("Horizontal");
            if (move.sqrMagnitude > 1f)
                move.Normalize();

            float speed = moveSpeed *
                          (Input.GetKey(KeyCode.LeftShift) ? sprintMultiplier : 1f);
            if (characterController != null && characterController.enabled)
            {
                if (characterController.isGrounded && verticalVelocity < 0f)
                    verticalVelocity = -0.5f;
                else
                    verticalVelocity += gravity * dt;
                characterController.Move((move * speed + Vector3.up * verticalVelocity) * dt);
            }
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

    private void OnControllerColliderHit(ControllerColliderHit hit)
    {
        if (collisionReported || hit.collider == null)
            return;
        collisionReported = true;
        Debug.Log($"JST_PLAYER_COLLISION_ACTIVE collider={hit.collider.name}");
    }
}
