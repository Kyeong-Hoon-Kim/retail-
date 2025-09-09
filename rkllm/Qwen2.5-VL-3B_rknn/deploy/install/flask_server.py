import subprocess
import uuid
from flask import Flask, request, jsonify

app = Flask(__name__)

# Start the demo executable as a persistent subprocess
proc = subprocess.Popen(
    ['./demo', './qwen2.5-vl-7b-vision_rk3588.rknn', './Qwen2.5-7B.rkllm', '128', '512'],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    bufsize=1  # Line-buffered
)

@app.route('/inference', methods=['POST'])
def inference():
    try:
        # Get the uploaded image and prompt
        file = request.files['image']
        prompt = request.form.get('prompt', '<image>Describe this image.')

        # Save the image to a temporary file
        temp_path = f"/tmp/{uuid.uuid4()}.jpg"
        file.save(temp_path)

        # Send image path and prompt to the model process
        proc.stdin.write(temp_path + '\n')
        proc.stdin.write(prompt + '\n')
        proc.stdin.flush()

        # Read the output
        output_lines = []
        started = False
        while True:
            line = proc.stdout.readline()
            if line == '':
                break  # EOF
            line = line.strip()
            if line == "<OUTPUT>":
                started = True
                continue
            if line == "<END_OF_OUTPUT>":
                break
            if started:
                output_lines.append(line)

        return jsonify({"result": ''.join(output_lines)})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=8080)
