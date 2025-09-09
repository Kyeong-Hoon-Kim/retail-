SINGLE_PROMPT = """
    <|im_start|>
    From the given image, tell me the **total number of items** you see.
    You will see one of three items: water bottle, cans, bag of chips, or empty shelf.

    **Constraints**
    1. Do NOT count items that are only very partially shown.
    2. If less than half of item is shown, don't count it.
    3. ONLY print a number, and DO NOT say any word.
    4. Maximum number of items possible is 1. If you count more than 1, you counted wrong so re-scan the image.
    5. If it is empty, output 0.
    <|im_end|>
"""


# 이미지 크기가 커질수록 system prompt에서 정의한 규칙들이 잘 안지켜짐 (prompt는 최대한 간소화)
SINGLE_PROMPT = """
    <|im_start|>
    You are a vision assistant. Given an image of a shelf, count the number of items and respond with only a number.
    <|im_end|>
"""



# SINGLE_PROMPT = """
#     <|im_start|>
#     You will be given an image of a shelf. Your goal is to count the number of items in the image.
#     If there are only 1 or 2 items on the shelf, it is considered "Very Low".
#     You are only to determine the answer from one of the three options:

#     1. Sufficient
#     2. Very Low
#     3. Empty

#     **Output Example**
#     Sufficient

#     <|im_end|>
# """

# SINGLE_PROMPT = """
#     <|im_start|>
#     An image of a shelf will be given to you.
#     Count the total number of items first.
#     The normal state of the shelf should have 2 items on the left, 2 items on the middle, 2 items on the right.
#     From left to right, count the number of items.
#     Is there 2 items on the left? 1 item? 0?
#     Is there 2 items on the middle? 1 item? 0?
#     Is there 2 items on the right? 1 item? 0?

#     Output the total number first, then left, middle, right.

#     **Output Format**
#     5212
# """
# SINGLE_PROMPT = """
#     <|im_start|>
#     From the given image, tell me the **total number of items** you see for **each positions**.
#     From left to right, if there are 2, 1, 1 items, then you must simply print 211.

#     **Constraints**
#     1. Do NOT count the the placeholder as 1, and just print 0 if nothing is on the placeholder.
#     2. ONLY print a number, and DO NOT say any word.
#     3. Do NOT count shadows.
#     <|im_end|>
# """

# SINGLE_PROMPT = """
#     <|im_start|>
#     You will be given 4 images in total. For each image, tell me the **total number of items** you see.

#     **Constraints**
#     1. Do NOT count the the placeholder as 1, and just print 0 if nothing is on the placeholder.
#     2. Do NOT count items that are only very partially shown.
#     3. ONLY print a number, and DO NOT say any word.
#     4. Do NOT count shadows.
#     <|im_end|>
# """