using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace FruitFlyViz.Editor
{
    public static class FlyVizSetup
    {
        private const string ScenePath = "Assets/Scenes/FlyViz.unity";

        [MenuItem("FruitFlyAI/Setup Scene")]
        public static void SetupScene()
        {
            Directory.CreateDirectory("Assets/Scenes");
            Scene scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            // Key sun light
            var sunGo = new GameObject("Directional Light");
            var sun = sunGo.AddComponent<Light>();
            sun.type = LightType.Directional;
            sun.intensity = 1.3f;
            sun.shadows = LightShadows.Soft;
            sunGo.transform.rotation = Quaternion.Euler(50f, -35f, 0f);

            // Soft fill light
            var fillGo = new GameObject("Fill Light");
            var fill = fillGo.AddComponent<Light>();
            fill.type = LightType.Directional;
            fill.intensity = 0.45f;
            fill.color = new Color(0.75f, 0.85f, 1.0f);
            fillGo.transform.rotation = Quaternion.Euler(20f, 145f, 0f);

            // Main camera with FlyOrbitCamera
            var camGo = new GameObject("Main Camera");
            camGo.tag = "MainCamera";
            var cam = camGo.AddComponent<Camera>();
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0.05f, 0.08f, 0.14f, 1f);
            cam.nearClipPlane = 0.05f;
            cam.farClipPlane = 200f;
            camGo.AddComponent<AudioListener>();
            var orbit = camGo.AddComponent<FlyOrbitCamera>();

            // FlyVizController hosting FlyMeshLoader + FlyBridgeClient
            var ctrlGo = new GameObject("FlyVizController");
            var loader = ctrlGo.AddComponent<FlyMeshLoader>();
            var client = ctrlGo.AddComponent<FlyBridgeClient>();
            client.meshLoader = loader;
            client.orbitCam = orbit;

            EditorSceneManager.SaveScene(scene, ScenePath);
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };

            PlayerSettings.companyName = "FruitFlyAI";
            PlayerSettings.productName = "FruitFlyAI 3D";
            PlayerSettings.runInBackground = true;
            AssetDatabase.SaveAssets();
            Debug.Log("FlyViz scene configured at " + ScenePath);
        }

        [MenuItem("FruitFlyAI/Build Windows x64 Player")]
        public static void SetupAndBuild()
        {
            SetupScene();
            Directory.CreateDirectory("Build");
            var opts = new BuildPlayerOptions
            {
                scenes = new[] { ScenePath },
                locationPathName = "Build/FruitFlyAI_3D.exe",
                target = BuildTarget.StandaloneWindows64,
                options = BuildOptions.None
            };
            var report = BuildPipeline.BuildPlayer(opts);
            Debug.Log("Build result: " + report.summary.result + " (" + report.summary.totalErrors + " errors)");
            if (report.summary.result != UnityEditor.Build.Reporting.BuildResult.Succeeded)
            {
                EditorApplication.Exit(1);
            }
        }
    }
}
