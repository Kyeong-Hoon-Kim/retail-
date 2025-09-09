import requests

# endpoint
url = "http://localhost:8000/analyze"

# Open the image file
with open("cropped_a6.png", "rb") as img:
    files = [("images", ("cropped_a6.png", img, "image/png"))]

    # Send POST request to FastAPI server
    response = requests.post(url, files=files)

# Print result
print("Server Response:")
print(response.status_code)
print(response.json())
