import os
from PIL import Image
import cv2
import os
def crop_img(img):
    # Load image
    #img = Image.open(img_path)
    # img = Image.open("./sooanp/qwen_codes/utils/2_0_2_2.jpg")

    width, height = img.size

    left_ratio = 385 / 3024
    top_ratio = 650 / 4032
    right_ratio = 1800 / 3024
    bottom_ratio = 3200 / 4032

    left = int(width * left_ratio)
    top = int(height * top_ratio)
    right = int(width * right_ratio)
    bottom = int(height * bottom_ratio)

    cropped = img.crop((left, top, right, bottom))


    
    # cropped.save("./cropped_shelf.png")

    return cropped



def crop_by_layer(img, save_dir="./sooanp/cropped_layers", num_layer=3):

    img_list = []
    # num_layer = 4
    width, height = img.size

    # left_ratio = 385 / 3024

    # right_ratio = 1800 / 3024
    left_ratio = 330 / 3024
    right_ratio = 2700 / 3024

    h_list = [int((550 + 730 * i)/4032 * height) for i in range(num_layer+1)]
    left = int(width * left_ratio)
    right = int(width * right_ratio)


    for i in range(num_layer):
        cropped = img.crop((left, h_list[i], right, h_list[i+1]))
        img_list.append(cropped)

    return img_list


# def crop_by_place(img, save_dir="./sooanp/cropped_layers", num_layer=3):

#     img_list = []
#     width, height = img.size

#     # left_ratio = 385 / 3024

#     # right_ratio = 1800 / 3024
#     left_ratio = 330 / 3024
#     right_ratio = 2700 / 3024

#     h_list = [int((400 + 1240 * i)/4032 * height) for i in range(num_layer+1)]
#     left = int(width * left_ratio)
#     right = int(width * right_ratio)

#     left_right_list = [int((150 + 890 * i)/3024 * width) for i in range(4)]
#     # # Ensure output folder exists
#     # os.makedirs(save_dir, exist_ok=True)
#     # x = 0x
#     for i in range(num_layer):
#         for j in range(3): # left to right
#             cropped = img.crop((left_right_list[j], h_list[i], left_right_list[j+1], h_list[i+1]))
#             img_list.append(cropped)
#             # x += 1
#         # Save each cropped image
#             # save_path = os.path.join(save_dir, f"layer_{x}.png")
#             # cropped.save(save_path)
#             # print(f"Saved: {save_path}")

#     return img_list

# img = Image.open("./imgs/warped_output.jpg")
# print(crop_by_place(img, num_layer=3))




def crop_by_place(img):
    img_list = []
    width, height = img.size

    crop_w = width // 3
    crop_h = height // 3

    for i in range(3):         # vertical slices
        for j in range(3):     # horizontal slices
            left = j * crop_w
            upper = i * crop_h
            right = left + crop_w if j < 2 else width    # handle last column
            lower = upper + crop_h if i < 2 else height  # handle last row

            cropped = img.crop((left, upper, right, lower))
            reshaped = cropped.resize((392,392))
            img_list.append(reshaped)
            # img_list.append(cropped)

    return img_list
