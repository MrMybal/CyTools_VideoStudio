# Documentation authoring

Edit the English and French pages in manual/en and manual/fr. Keep page IDs and
explicit anchors identical. The build requires Node.js 22 or later.

From the application root, run:

    python app/.CyDocBuild/build.py --install --check

The reader opens at app/Documentation/Documentation.html. DocAI.md is
generated separately for assistant integrations. Distribute Documentation
with the app and keep .CyDocBuild as an authoring directory.
