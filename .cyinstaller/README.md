# Release packaging

## Installation directories

Keep `app.name` and the shortcut name set to `CyTools_VideoStudio`. Omit `install.default_dir` so the engine keeps its per-user parent and uses the application name as the final folder. Keep `install.allow_custom_dir` set to `true`. Existing installations keep their recorded path. The native Debian package keeps its package-managed layout, and the portable ZIP keeps its relative paths.

Validate the default and a custom directory using the actual Windows setup and Linux `.run` in isolated environments. Check the shortcut, uninstall display name, and data retention during an in-place update.

Prepare the application staging directory for the target operating system, with its compiled launcher, private Python runtime, app, LICENCES and an empty data directory. Generate the offline reader from app/.CyDocBuild/build.py before staging the documentation.

Obtain the native CyInstaller 0.1.0 engine from the [official releases](https://github.com/MrMybal/CyInstaller/releases). Compare the downloaded engine's SHA-256 to the GitHub release asset digest before running it.

From the repository root, run the matching native executable with the target platform win-x64 or linux-x64. Run the Linux build with the Linux engine in WSL.

    cyinstall release --manifest .cyinstaller/cyinstaller.json --changelog CHANGELOG.md --app-dir STAGING --version VERSION --platform PLATFORM --out OUTPUT --no-websetup

Assemble both platform outputs and run release-manifest to generate the combined update.json. Distribute both full portable ZIPs and their update payloads. The application uses the GitHub release mode and checks the payload's SHA-256 over HTTPS. Install a .deb with apt install ./package.deb. APT manages the system files and working data belongs to the user's XDG directory.
