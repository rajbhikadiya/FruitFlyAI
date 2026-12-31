using UnityEngine;

namespace FruitFlyViz
{
    /// <summary>
    /// Smooth orbit/follow camera tracking the MuJoCo fly thorax.
    /// </summary>
    public class FlyOrbitCamera : MonoBehaviour
    {
        public Transform target;
        public float yawDeg = 38f;
        public float pitchDeg = 22f;
        public float distance = 5.2f;
        public Vector3 panOffset = new Vector3(0f, -0.35f, 0f);

        private Vector3 _smoothedCenter;
        private bool _initialized;

        public void SetPreset(string preset)
        {
            panOffset = new Vector3(0f, -0.35f, 0f);
            switch (preset)
            {
                case "side":
                    yawDeg = 90f;
                    pitchDeg = 8f;
                    distance = 4.6f;
                    break;
                case "top":
                    yawDeg = 0f;
                    pitchDeg = 85f;
                    distance = 5.5f;
                    break;
                case "front":
                    yawDeg = 0f;
                    pitchDeg = 12f;
                    distance = 4.4f;
                    break;
                default:
                    yawDeg = 38f;
                    pitchDeg = 22f;
                    distance = 5.2f;
                    break;
            }
        }

        private void LateUpdate()
        {
            if (!GUIUtility.hotControl.Equals(0)) return;

            bool overHud = Input.mousePosition.x < 310
                           || Input.mousePosition.x > Screen.width - 330
                           || Input.mousePosition.y < 180;
            if (!overHud)
            {
                if (Input.GetMouseButton(0))
                {
                    yawDeg += Input.GetAxis("Mouse X") * 3.8f;
                    pitchDeg = Mathf.Clamp(pitchDeg - Input.GetAxis("Mouse Y") * 3.2f, -10f, 88f);
                }
                if (Input.GetMouseButton(1) || Input.GetMouseButton(2))
                {
                    Vector3 right = transform.right;
                    Vector3 up = transform.up;
                    panOffset -= (right * Input.GetAxis("Mouse X") + up * Input.GetAxis("Mouse Y")) * (distance * 0.03f);
                }
                float scroll = Input.GetAxis("Mouse ScrollWheel");
                if (Mathf.Abs(scroll) > 1e-4f)
                {
                    distance = Mathf.Clamp(distance * (1f - scroll * 0.8f), 1.2f, 35.0f);
                }
            }

            Vector3 anchor = target != null ? target.position + panOffset : panOffset;
            if (!_initialized)
            {
                _smoothedCenter = anchor;
                _initialized = true;
            }
            else
            {
                _smoothedCenter = Vector3.Lerp(_smoothedCenter, anchor, 1f - Mathf.Exp(-Time.deltaTime * 14f));
            }

            Quaternion rot = Quaternion.Euler(pitchDeg, yawDeg, 0f);
            transform.position = _smoothedCenter - rot * Vector3.forward * distance;
            transform.LookAt(_smoothedCenter);
        }
    }
}
