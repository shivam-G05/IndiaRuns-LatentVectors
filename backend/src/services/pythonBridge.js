const path = require('path');
const { spawn } = require('child_process');

const REPO_ROOT = path.resolve(__dirname, '..', '..', '..');

function pythonBin() {
    if (process.env.PYTHON_BIN) return process.env.PYTHON_BIN;
    const venvPython = process.platform === 'win32'
        ? path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
        : path.join(REPO_ROOT, '.venv', 'bin', 'python');
    return venvPython;
}

/**
 * Runs a python script under IndiaRuns/scripts and expects a single JSON
 * value printed to stdout. Mirrors the spawn-based bridge used by the
 * sibling AI-Resume-Analyzer backend (process_url_with_python.py pattern).
 */
function runPythonJSON(scriptRelPath, args = [], { timeoutMs = 120000, input = null } = {}) {
    return new Promise((resolve, reject) => {
        const scriptPath = path.join(REPO_ROOT, scriptRelPath);
        const proc = spawn(pythonBin(), [scriptPath, ...args], { timeout: timeoutMs });

        let stdout = '';
        let stderr = '';
        proc.stdout.on('data', (chunk) => { stdout += chunk.toString(); });
        proc.stderr.on('data', (chunk) => { stderr += chunk.toString(); });

        proc.on('close', (code) => {
            if (code !== 0) {
                return reject(new Error(stderr || `python exited with code ${code}`));
            }
            try {
                resolve(JSON.parse(stdout));
            } catch (err) {
                reject(new Error(`Invalid JSON from ${scriptRelPath}: ${err.message}\nOutput: ${stdout.slice(0, 2000)}`));
            }
        });

        proc.on('error', (err) => reject(new Error(`Failed to start python: ${err.message}`)));

        if (input !== null) {
            proc.stdin.write(input);
        }
        proc.stdin.end();
    });
}

module.exports = { runPythonJSON, REPO_ROOT };
