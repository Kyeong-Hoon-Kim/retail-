# SINGLE_2_PROMPT = """
#     <|im_start|>
#     You will be given 2 consecutive images of a shelf. Your goal is to compare the two images and see if there's a change.
#     From each images, tell me the **total number of items** you see.

#     **Output Format**
#     2 [bottle, bottle] -> 1 [bottle]

#     **Constraints**
#     1. Just print 0 if nothing is on the placeholder.
#     2. print a number, and the list of items you see.
#     3. Maximum number of items possible is 2. If you count more than 2, you counted wrong so re-scan the image.
#     4. Strictly follow the output format
#     <|im_end|>
# """

# SINGLE_2_PROMPT = """
#     <|im_start|>
#     You will be given 2 consecutive images of a shelf. Your goal is to compare the two images and see if there's a change.
#     From each image, verify if there is an item or not.

#     **Output Format**
#     0 -> 1

#     **Constraints**
#     1. Strictly follow the output format
#     2. Maximum number of items possible is 1.
#     3. If there is an item on the shelf, it is 1.
#     4. If there is nothing on the shelf, it is 0.
#     <|im_end|>
# """

SINGLE_2_PROMPT = """
    <|im_start|>
    You will be given 2 consecutive images of a shelf. Your goal is to compare the two images and see if there's a change.
    You are only to determine the answer from one of the four options:
    1. Full (No change)
    2. Decreased Partially
    3. Decreased Significantly
    4. Empty

    **Output Example**
    2. Decreased Partially

    <|im_end|>
"""