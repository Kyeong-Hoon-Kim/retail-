import matplotlib.pyplot as plt

# Data
img_size = [28, 70, 112, 154, 196, 238, 280, 322, 364, 406, 448]

accuracy_7B = [0.8755555555555555, 0.7911111111111111, 0.7333333333333333, 0.8533333333333334, 
               0.88, 0.8311111111111111, 0.9511111111111111, 0.9333333333333333, 
               0.9733333333333334, 0.9555555555555556, 0.9733333333333334]
total_time_7B = [124.37590503692627, 171.46308875083923, 213.07744002342224, 236.9973018169403, 
                 299.28403782844543, 314.3041920661926, 408.7533621788025, 562.711668252945, 
                 641.0590097904205, 678.8319039344788, 852.5611600875854]

accuracy_3B = [0.5377777777777778, 0.48444444444444446, 0.8133333333333334, 0.8044444444444444, 
               0.84, 0.7377777777777778, 0.8311111111111111, 0.8088888888888889, 
               0.8355555555555556, 0.8755555555555555, 0.9066666666666666]
total_time_3B = [67.63360595703125, 91.41672897338867, 132.1286518573761, 143.7449460029602, 
                 183.29736995697021, 206.98336505889893, 256.6392538547516, 356.98422384262085, 
                 401.3548672199249, 427.84395003318787, 547.779993057251]

# Average inference time per image
avg_time_per_image_3B = [t / 225 * 9 for t in total_time_3B]
avg_time_per_image_7B = [t / 225 * 9 for t in total_time_7B]

# Create figure with 3 plots side by side
fig, axs = plt.subplots(1, 3, figsize=(18, 5))

# Accuracy plot
axs[0].plot(img_size, accuracy_3B, marker='o', color='b', label='3B')
axs[0].plot(img_size, accuracy_7B, marker='o', color='g', label='7B')
axs[0].set_title('Accuracy vs Image Size')
axs[0].set_xlabel('Image Size')
axs[0].set_ylabel('Accuracy')
axs[0].legend()

# Average inference time plot
axs[1].plot(img_size, avg_time_per_image_3B, marker='o', color='b', label='3B')
axs[1].plot(img_size, avg_time_per_image_7B, marker='o', color='g', label='7B')
axs[1].set_title('Average Inference Time per Image vs Image Size')
axs[1].set_xlabel('Image Size')
axs[1].set_ylabel('Avg Inference Time (seconds)')
axs[1].legend()

# Time vs Accuracy plot with lines connecting dots
axs[2].plot(avg_time_per_image_3B, accuracy_3B, marker='o', color='b', label='3B')
axs[2].plot(avg_time_per_image_7B, accuracy_7B, marker='o', color='g', label='7B')

# Add labels with image size
for x, y, s in zip(avg_time_per_image_3B, accuracy_3B, img_size):
    axs[2].text(x, y, f'({s})', fontsize=8, color='b')

for x, y, s in zip(avg_time_per_image_7B, accuracy_7B, img_size):
    axs[2].text(x, y, f'({s})', fontsize=8, color='g')

axs[2].set_title('Accuracy vs Avg Inference Time per Image')
axs[2].set_xlabel('Avg Inference Time (seconds)')
axs[2].set_ylabel('Accuracy')
axs[2].legend()

plt.tight_layout()
plt.show()









import matplotlib.pyplot as plt

# Data
img_types = ['original', 'gaussian noise', 'denoise', 'gaussian blurr', 'laplacian', 'BGR', 'gray']
accuracies = [80.44, 80.00, 77.78, 77.78, 88.00, 77.78, 88.44]
total_times = [114.7754602432251, 123.14095997810364, 121.52753806114197, 123.33836579322815, 123.49861717224121, 124.18042802810669, 123.814]

# Compute avg inference time per image
avg_times = [t / 225 * 9 for t in total_times]

# Create figure with 2 subplots
fig, axs = plt.subplots(1, 2, figsize=(12, 5))

# Accuracy plot
axs[0].bar(img_types, accuracies, color='skyblue')
axs[0].set_title('Accuracy vs Image Type')
axs[0].set_xlabel('Image Type')
axs[0].set_ylabel('Accuracy (%)')
axs[0].set_xticklabels(img_types, rotation=45, ha='right')

# Avg inference time plot
axs[1].bar(img_types, avg_times, color='salmon')
axs[1].set_title('Average Inference Time per Image vs Image Type')
axs[1].set_xlabel('Image Type')
axs[1].set_ylabel('Avg. Time (s)')
axs[1].set_xticklabels(img_types, rotation=45, ha='right')

plt.tight_layout()
plt.show()





# 7B Model plot
# Data
img_types = ['original', 'laplacian', 'gray']
accuracies = [0.7155555555555555, 0.8266666666666667, 0.6222222222222222]
total_times = [217.89012384414673, 232.83977389335632, 237.81147289276123]

# Compute avg inference time per image
avg_times = [t / 225 * 9 for t in total_times]

# Create figure with 2 subplots
fig, axs = plt.subplots(1, 2, figsize=(12, 5))

# Accuracy plot
axs[0].bar(img_types, accuracies, color='skyblue')
axs[0].set_title('Accuracy vs Image Type')
axs[0].set_xlabel('Image Type')
axs[0].set_ylabel('Accuracy (%)')
axs[0].set_xticklabels(img_types, rotation=45, ha='right')


# Avg inference time plot
axs[1].bar(img_types, avg_times, color='salmon')
axs[1].set_title('Average Inference Time per Image vs Image Type')
axs[1].set_xlabel('Image Type')
axs[1].set_ylabel('Avg. Time (s)')
axs[1].set_xticklabels(img_types, rotation=45, ha='right')


plt.tight_layout()
plt.show()



# 7B Plot by scale factor
import matplotlib.pyplot as plt

# === Correct scale factors for each dataset ===
scale_factors_7B = [0.25, 0.5, 1, 2, 4, 6, 8, 10, 12]
scale_factors_3B = [0.25, 0.5, 1, 2, 4, 6, 8, 10, 12]
scale_factors_3B_laplacian = [0.25, 0.5,  1, 2, 4, 6, 8, 10]

accuracies_7B = [0.8933333333333333, 0.8977777777777778, 0.8177777777777778, 0.8266666666666667, 
                 0.8177777777777778, 0.8222222222222222, 0.8177777777777778, 0.8222222222222222, 
                 0.8266666666666667]
times_7B = [235.67513585090637, 223.72869110107422, 225.03199100494385, 223.25814008712769, 
            226.95849084854126, 226.35041689872742, 228.3851068019867, 228.60278224945068, 
            230.08323216438293]

accuracies_3B = [0.7911111111111111, 0.7777777777777778, 0.7777777777777778, 0.8044444444444444, 
                 0.7866666666666666, 0.7688888888888888, 0.7822222222222223, 0.7733333333333333, 
                 0.7733333333333333]
times_3B = [98.23383092880249, 102.56664085388184, 119.44542098045349, 121.16965126991272, 
            127.11792016029358, 127.55179476737976, 128.8427152633667, 126.77613401412964, 
            128.052818775177]

accuracies_3B_laplacian = [0.8444444444444444, 0.8355555555555556, 0.8444444444444444, 0.8355555555555556, 0.8488888888888889, 0.8711111111111111, 0.8577777777777778, 0.8666666666666667]
times_3B_laplacian = [116.60936379432678, 125.20802402496338,
                      126.92375779151917, 130.97807097434998, 132.92743706703186,
                      131.32452702522278, 131.20947098731995, 132.1614270210266]

accuracies_7B_laplacian = [0.7422222222222222, 0.7511111111111111, 0.6577777777777778, 0.6933333333333334, 0.6444444444444445, 0.6488888888888888, 0.68, 0.6577777777777778]
times_7B_laplacian = [195.9580419063568, 215.7995729446411, 210.7651858329773, 215.96848511695862, 218.3900499343872, 222.8024218082428, 215.0377538204193, 221.03531002998352]
# === Normalize times ===
times_7B = [t / 255 * 9 for t in times_7B]
times_3B = [t / 255 * 9 for t in times_3B]
times_3B_laplacian = [t / 255 * 9 for t in times_3B_laplacian]
times_7B_laplacian = [t/255*9 for t in times_7B_laplacian]

# === Create plots ===
fig, axs = plt.subplots(1, 2, figsize=(12, 5))

# Accuracy plot
axs[0].plot(scale_factors_7B, accuracies_7B, marker='o', color='green', label="7B")
axs[0].plot(scale_factors_3B, accuracies_3B, marker='o', color='blue', label="3B")
axs[0].plot(scale_factors_3B_laplacian, accuracies_3B_laplacian, marker='o', color='red', label='3B_laplacian')
# axs[0].plot(scale_factors_3B_laplacian, accuracies_7B_laplacian, marker='o', color='orange', label='7B_laplacian')
axs[0].set_title("Accuracy vs Scale Factor")
axs[0].set_xlabel("Scale Factor")
axs[0].set_ylabel("Accuracy")
axs[0].grid(True)
axs[0].legend()

# Inference time plot
axs[1].plot(scale_factors_7B, times_7B, marker='o', color='green', label='7B')
axs[1].plot(scale_factors_3B, times_3B, marker='o', color='blue', label='3B')
axs[1].plot(scale_factors_3B_laplacian, times_3B_laplacian, marker='o', color='red', label='3B_laplacian')
axs[1].set_title("Avg Inference Time vs Scale Factor")
axs[1].set_xlabel("Scale Factor")
axs[1].set_ylabel("Inference Time (s)")
axs[1].grid(True)
axs[1].legend()

plt.tight_layout()
plt.show()





import matplotlib.pyplot as plt

# === RGB version ===
strength_list_rgb = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
accuracies_rgb = [0.8044444444444444, 0.84, 0.8622222, 0.88, 0.888888888, 0.8755555555555555, 0.8444444444444444, 0.8133333333333334]
times_rgb = [134.34503769874573, 140.8094940185547, 107.525, 140.03923678398132, 144.60960, 148.80815982818604, 145.14972019195557, 140.48347187042236]
# Normalize time if you want
times_rgb = [t/255*9 for t in times_rgb]

# === Gray version ===
strength_list_gray = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
accuracies_gray = [0.8844444444444445, 0.8488888888888889, 0.8, 0.7377777777777778, 0.72, 0.6577777777777778, 0.5911111111111111, 0.5466666666666666]
times_gray = [105.2383816242218, 149.97625923156738, 138.11458802223206, 137.70561599731445, 140.76313495635986, 144.24939131736755, 141.39792680740356, 142.2158968448639]

# === Create plots ===
fig, axs = plt.subplots(1, 2, figsize=(12, 5))

# 1. Accuracy vs Strength
axs[0].plot(strength_list_rgb, accuracies_rgb, marker='o', color='blue', label='RGB')
axs[0].plot(strength_list_gray, accuracies_gray, marker='s', color='red', label='Gray')
axs[0].set_title("Accuracy vs Laplacian Strength")
axs[0].set_xlabel("Laplacian Strength")
axs[0].set_ylabel("Accuracy")
axs[0].grid(True)
axs[0].legend()

# 2. Inference Time vs Strength
axs[1].plot(strength_list_rgb, times_rgb, marker='o', color='green', label='RGB')
axs[1].plot(strength_list_gray, times_gray, marker='s', color='orange', label='Gray')
axs[1].set_title("Inference Time vs Laplacian Strength")
axs[1].set_xlabel("Laplacian Strength")
axs[1].set_ylabel("Time (s)")
axs[1].grid(True)
axs[1].legend()

plt.tight_layout()
plt.show()
