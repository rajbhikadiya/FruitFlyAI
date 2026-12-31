using UnityEngine;

namespace FruitFlyViz
{
    /// <summary>
    /// Automatically initializes the FruitFlyAI 3D visualizer on play if the
    /// scene does not already contain a FlyBridgeClient (zero manual setup).
    /// </summary>
    public static class FlyVizBootstrap
    {
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void EnsureVisualizerInitialized()
        {
            if (Object.FindAnyObjectByType<FlyBridgeClient>() != null)
            {
                return;
            }

            // Ensure directional lighting exists
            if (Object.FindAnyObjectByType<Light>() == null)
            {
                var sunGo = new GameObject("Directional Light");
                var sun = sunGo.AddComponent<Light>();
                sun.type = LightType.Directional;
                sun.intensity = 1.3f;
                sun.shadows = LightShadows.Soft;
                sunGo.transform.rotation = Quaternion.Euler(50f, -35f, 0f);
            }

            // Ensure camera with FlyOrbitCamera exists
            Camera cam = Camera.main;
            if (cam == null)
            {
                var camGo = new GameObject("Main Camera");
                camGo.tag = "MainCamera";
                cam = camGo.AddComponent<Camera>();
            }
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0.05f, 0.08f, 0.14f, 1f);
            cam.nearClipPlane = 0.05f;
            cam.farClipPlane = 200f;
            var orbit = cam.GetComponent<FlyOrbitCamera>() ?? cam.gameObject.AddComponent<FlyOrbitCamera>();

            // Create FlyVizController
            var ctrlGo = new GameObject("FlyVizController");
            var loader = ctrlGo.AddComponent<FlyMeshLoader>();
            var client = ctrlGo.AddComponent<FlyBridgeClient>();
            client.meshLoader = loader;
            client.orbitCam = orbit;
        }
    }
}
