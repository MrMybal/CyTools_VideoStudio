"""Generate the static part of CyTool.json. Per-workflow operations are added at runtime by tool.py."""
import json
from pathlib import Path

APP = Path(__file__).resolve().parent
VERSION = '0.1.0'

PACK_ITEM = {'type': 'object', 'properties': {'id': {'type': 'string'}, 'version': {'type': 'string'}, 'url': {'type': 'string'}, 'source': {'enum': ['cnr', 'git']}},
             'required': ['id'], 'additionalProperties': True}
MODEL_ITEM = {'type': 'object', 'properties': {'name': {'type': 'string'}, 'category': {'type': 'string'}, 'url': {'type': 'string'}, 'sha256': {'type': 'string'}, 'sizeBytes': {'type': 'integer'}},
              'required': ['name'], 'additionalProperties': True}
ANY_OBJECT = {'type': 'object', 'additionalProperties': True}
BYPASS = {'type': 'array', 'items': {'type': 'string'}, 'default': [], 'x-cy-kind': 'Array', 'x-cy-ui': {'advanced': True},
          'description': 'Node ids to bypass at run time (like Ctrl+B in ComfyUI), e.g. TorchCompile or SageAttention patch nodes whose dependencies are absent on this server'}


def op(identifier, name, description, properties, required=(), outputs=None, *, cancel=True, progress=False, ram=512 * 1024 ** 2, duration=None, disk=0):
    result = {'id': identifier, 'name': name, 'description': description,
              'inputSchema': {'type': 'object', 'properties': properties, 'required': list(required), 'additionalProperties': False},
              'outputSchema': outputs or ANY_OBJECT, 'resourceRequirements': {'ramBytes': ram, **({'diskBytes': disk} if disk else {})},
              'supportedBackends': [], 'permissions': [], 'canRunAsync': True, 'canCancel': cancel, 'supportsProgress': progress}
    if duration: result['estimatedDurationSeconds'] = duration
    return result


OPERATIONS = [
    op('import_workflow', 'Import workflow', 'Import a ComfyUI workflow (graph saved by the editor, API prompt, or a .cyflow bundle). Analyses node packs, model files and exposable inputs; optionally installs missing node packs and downloads missing models.',
       {'path': {'type': 'string', 'x-cy-kind': 'File', 'description': 'Workflow JSON, or .cyflow folder / .cyflow.zip bundle'},
        'name': {'type': 'string', 'default': '', 'description': 'Display name; defaults to the file name'},
        'install_node_packs': {'type': 'boolean', 'default': False, 'x-cy-kind': 'Boolean', 'description': 'Install missing node packs into the configured ComfyUI'},
        'accept_third_party_code': {'type': 'boolean', 'default': False, 'x-cy-kind': 'Boolean', 'description': 'Required to install node packs unless autoInstallNodePacks is enabled in the settings'},
        'download_models': {'type': 'boolean', 'default': False, 'x-cy-kind': 'Boolean', 'description': 'Download missing models with a known URL into the models folder'},
        'refresh_catalogs': {'type': 'boolean', 'default': False, 'x-cy-kind': 'Boolean', 'x-cy-ui': {'advanced': True}}},
       ['path'], progress=True, duration=60),
    op('extract_workflow', 'Extract workflow from media', 'Read the ComfyUI workflow and/or API prompt embedded in an image (PNG text chunks, WebP/JPEG EXIF) or a video (VHS metadata comment). Writes them as JSON files and optionally imports the workflow.',
       {'path': {'type': 'string', 'x-cy-kind': 'File', 'description': 'Image or video produced by ComfyUI'},
        'import': {'type': 'boolean', 'default': True, 'x-cy-kind': 'Boolean', 'description': 'Import the extracted workflow (editor graph preferred, else API prompt)'},
        'name': {'type': 'string', 'default': '', 'description': 'Display name; defaults to the media file name'},
        'destination': {'type': 'string', 'default': '', 'x-cy-kind': 'Directory', 'description': 'Also copy the extracted JSON files there'}},
       ['path'], progress=True, duration=30),
    op('list_workflows', 'List workflows', 'List imported workflows with their dependency summary.', {}, cancel=False),
    op('inspect_workflow', 'Inspect workflow', 'Full analysis of an imported workflow: node packs, models, inputs, outputs and current installation status.',
       {'workflowId': {'type': 'string', 'description': 'Imported workflow id (see list_workflows)'},
        'refresh_catalogs': {'type': 'boolean', 'default': False, 'x-cy-kind': 'Boolean', 'x-cy-ui': {'advanced': True}}}, ['workflowId']),
    op('remove_workflow', 'Remove workflow', 'Move an imported workflow to data/workflows/.trash (never deleted).', {'workflowId': {'type': 'string'}}, ['workflowId'], cancel=False),
    op('run_workflow', 'Run workflow', 'Execute an imported workflow on the configured ComfyUI server. Inputs are keyed as in inspect_workflow (n<node>_<input>); file inputs accept absolute local paths.',
       {'workflowId': {'type': 'string'}, 'inputs': {**ANY_OBJECT, 'default': {}, 'x-cy-kind': 'Object', 'description': 'Values for exposed inputs (see inspect_workflow.inputs)'},
        'randomize_seeds': {'type': 'boolean', 'default': False, 'x-cy-kind': 'Boolean', 'description': 'Draw new random seeds for every seed input not explicitly set'},
        'bypass_nodes': BYPASS,
        'timeout_seconds': {'type': 'integer', 'minimum': 10, 'maximum': 86400, 'default': 7200, 'x-cy-ui': {'advanced': True}}},
       ['workflowId'], progress=True, ram=1024 ** 3, duration=300),
    op('install_node_packs', 'Install node packs', 'Install custom node packs (registry version or git commit) into the ComfyUI custom_nodes folder and their pip requirements into the engine environment. Third-party code: requires accept_third_party_code or the autoInstallNodePacks setting.',
       {'workflowId': {'type': 'string', 'default': '', 'description': 'Install every missing pack of this workflow'},
        'packs': {'type': 'array', 'items': PACK_ITEM, 'default': [], 'x-cy-kind': 'Array', 'description': 'Explicit packs instead of a workflow'},
        'accept_third_party_code': {'type': 'boolean', 'default': False, 'x-cy-kind': 'Boolean'},
        'restart_server': {'type': 'boolean', 'default': True, 'x-cy-kind': 'Boolean', 'description': 'Restart the embedded server so new nodes load'}},
       progress=True, duration=300),
    op('install_models', 'Install models', 'Download missing model files (https, resumable, verified when a SHA256 is known) into the models folder or a chosen destination.',
       {'workflowId': {'type': 'string', 'default': ''}, 'models': {'type': 'array', 'items': MODEL_ITEM, 'default': [], 'x-cy-kind': 'Array'},
        'destination': {'type': 'string', 'default': '', 'x-cy-kind': 'Directory', 'description': 'Root models folder; empty = the configured models folder'},
        'urls': {**ANY_OBJECT, 'default': {}, 'x-cy-kind': 'Object', 'description': 'Manual URL per model name for files without a known source'},
        'categories': {**ANY_OBJECT, 'default': {}, 'x-cy-kind': 'Object', 'description': 'Manual folder (category) per model name'}},
       progress=True, duration=1800, disk=10 * 1024 ** 3),
    op('export_bundle', 'Export bundle', 'Export a workflow with everything needed to reproduce it elsewhere: graph, API prompt, node pack pins (version/commit/url), model list with SHA256 and URLs, engine revision. Optionally copies the model files.',
       {'workflowId': {'type': 'string'}, 'destination': {'type': 'string', 'default': '', 'x-cy-kind': 'Directory'},
        'include_models': {'type': 'boolean', 'default': False, 'x-cy-kind': 'Boolean'}, 'zip': {'type': 'boolean', 'default': False, 'x-cy-kind': 'Boolean'}},
       ['workflowId'], progress=True, duration=120),
    op('server_status', 'Server status', 'State of the configured ComfyUI backend: reachability, version, embedded engine installation, installed node packs and model folders.',
       {'probe': {'type': 'boolean', 'default': True, 'x-cy-kind': 'Boolean'}}, cancel=False),
    op('install_engine', 'Install embedded engine', 'Clone ComfyUI into runtime/ComfyUI at a release tag and build its private Python environment (PyTorch from the configured index). Several GB; resumable by re-running.',
       {'ref': {'type': 'string', 'default': '', 'description': 'Git tag/branch/commit; empty = latest GitHub release'}}, progress=True, duration=1800, disk=12 * 1024 ** 3),
    op('rollback_engine', 'Rollback embedded engine', 'Check out the previously installed engine revision recorded in runtime/engine.json.', {}, progress=True, duration=60),
    op('verify_models', 'Verify downloaded models', 'Re-verify size/SHA256 of every model downloaded by this Tool against its installation receipt.', {}, progress=True, duration=300),
    op('start_server', 'Start embedded server', 'Start (or restart) the embedded ComfyUI server.', {'restart': {'type': 'boolean', 'default': False, 'x-cy-kind': 'Boolean'}}, progress=True, duration=120),
    op('stop_server', 'Stop embedded server', 'Stop the embedded ComfyUI server and free its GPU memory.', {}, cancel=False),
    op('refresh_catalogs', 'Refresh catalogues', 'Download the node pack and model catalogues used to resolve dependencies.', {}, duration=60),
    op('get_settings', 'Get settings', 'Current Tool settings (no secrets).', {}, cancel=False),
    op('update_settings', 'Update settings', 'Merge settings: backend (external|embedded), externalUrl, sharedModelDirs, modelsDir, autoInstallNodePacks, autoInstallModels, runInstallScripts, embedded.*',
       {'settings': {**ANY_OBJECT, 'x-cy-kind': 'Object'}}, ['settings'], cancel=False),
]


def manifest():
    return {
        'schemaVersion': 1, 'protocolVersion': '1.0', 'id': 'cy.tool.comfyflow', 'name': 'CyTools_ComfyFlow', 'displayName': 'CyTools ComfyFlow', 'version': VERSION,
        'description': 'Import ComfyUI workflows, resolve their node packs and models, and run them as typed operations on an embedded or external ComfyUI server.',
        'vendor': 'Cyberalien', 'author': 'Cyberalien', 'executable': 'runtime/python/Scripts/python.exe app/tool.py',
        'categories': ['image', 'video', 'audio', 'utility'], 'tags': ['comfyui', 'workflow', 'diffusion'],
        'capabilities': ['jobs', 'cancellation', 'progress', 'events'],
        'backends': [
            {'id': 'external', 'name': 'External ComfyUI server', 'models': [], 'shareableModelInstance': False, 'threadSafe': False, 'concurrentInference': False, 'maxConcurrentInference': 1,
             'source': 'https://github.com/Comfy-Org/ComfyUI', 'license': 'GPL-3.0 (ComfyUI)', 'licenseUrl': 'https://github.com/Comfy-Org/ComfyUI/blob/master/LICENSE'},
            {'id': 'embedded', 'name': 'Embedded ComfyUI engine (runtime/ComfyUI)', 'models': [], 'shareableModelInstance': True, 'threadSafe': False, 'concurrentInference': False, 'maxConcurrentInference': 1,
             'source': 'https://github.com/Comfy-Org/ComfyUI', 'license': 'GPL-3.0 (ComfyUI)', 'licenseUrl': 'https://github.com/Comfy-Org/ComfyUI/blob/master/LICENSE'}],
        'platforms': [{'os': 'Windows', 'architecture': 'x64', 'status': 'Experimental', 'computeBackends': ['CUDA', 'CPU']},
                      {'os': 'Linux', 'architecture': 'x64', 'status': 'Experimental', 'computeBackends': ['CUDA', 'CPU']}],
        'interfaces': ['Native', 'CLI', 'JSONL', 'HTTP', 'MCP', 'ImGui'],
        'runtimeRequirements': [], 'concurrency': {'policy': 'Sequential', 'maxWorkers': 1},
        'operations': OPERATIONS, 'idleUnloadPolicy': 'Custom',
        'standaloneExecutable': 'CyTools_ComfyFlow.exe', 'license': 'Not declared', 'repository': '',
        'extensions': {'cyflow': {'dynamicOperations': 'wf_<workflowId> operations are generated from data/workflows at runtime start; restart after importing to expose them to MCP. run_workflow works without restart.'}},
    }


if __name__ == '__main__':
    (APP / 'CyTool.json').write_text(json.dumps(manifest(), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('CyTool.json written with', len(OPERATIONS), 'static operations')
