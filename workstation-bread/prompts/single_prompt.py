

# 마찬가지 탑다운으로 wide view, middle view, small view 이미지 세개 주고 테스트해보기
SINGLE_PROMPT = """
    <|im_start|>
    You will be given an image of breads. Output the number of breads. If you are not sure, just count the number of brown objects you see. Respond with only a number.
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