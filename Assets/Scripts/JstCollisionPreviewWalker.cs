using UnityEngine;

/// <summary>
/// Collision-aware movement used only by the generated collision preview scene.
/// The production JSTWorld scene does not reference this component.
/// </summary>
[RequireComponent(typeof(CharacterController))]
public sealed class JstCollisionPreviewWalker : MonoBehaviour
{
    [SerializeField] private float walkSpeed = 2.8f;
    [SerializeField] private float sprintMultiplier = 2f;

    private CharacterController controller;
    private Vector3 spawnPosition;

    private void Awake()
    {
        controller = GetComponent<CharacterController>();
        spawnPosition = transform.position;
    }

    private void Update()
    {
        if (controller == null)
            return;

        Vector3 forward = transform.forward;
        Vector3 right = transform.right;
        forward.y = 0f;
        right.y = 0f;
        forward.Normalize();
        right.Normalize();

        float verticalInput = 0f;
        if (Input.GetKey(KeyCode.E) || Input.GetKey(KeyCode.Space))
            verticalInput += 1f;
        if (Input.GetKey(KeyCode.Q) || Input.GetKey(KeyCode.LeftControl))
            verticalInput -= 1f;

        Vector3 movement = forward * Input.GetAxisRaw("Vertical") +
                           right * Input.GetAxisRaw("Horizontal") +
                           Vector3.up * verticalInput;
        if (movement.sqrMagnitude > 1f)
            movement.Normalize();

        float speed = walkSpeed * (Input.GetKey(KeyCode.LeftShift) ? sprintMultiplier : 1f);
        controller.Move(movement * speed * Time.deltaTime);

        // Recover from an accidental fall outside the candidate mesh without changing the scene.
        if (transform.position.y < -12f)
        {
            controller.enabled = false;
            transform.position = spawnPosition;
            controller.enabled = true;
        }
    }

    private void OnGUI()
    {
        GUI.Box(new Rect(12f, 12f, 330f, 68f),
            "Collision Preview\nWASD: move   Q/E or Ctrl/Space: down/up   Shift: fast\nMouse drag: look   Wheel: zoom");
    }
}
