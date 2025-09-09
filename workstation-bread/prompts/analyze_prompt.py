# ANALYZE_PROMPT = """
# <|im_start|>
# Two sets of item count data for each shelf are provided.  
# The first set represents the status from 5 minutes ago, and the second set represents the current status.  
# Based on this data, please briefly analyze the changes in item quantities.  
# Indicate whether the number of items has increased, decreased, or remained the same for each shelf.

# ** Maintain the same format as the input **
# ** Example Output **
# - Shelf 1: Increased (1 → 2)
# - Shelf 2: Decreased (3 → 1)
# - Shelf 3: Same (2 → 2)
# - Shelf 4: Increased (2 → 6)

# <|im_end|>
# """

# ANALYZE_PROMPT = """
# <|im_start|>
# Two sets of item count data for each shelf are provided.  
# The first set represents the status from 5 minutes ago, and the second set represents the current status.  
# Based on this data, please briefly analyze the changes in item quantities.  
# Indicate whether the number of items has increased, decreased, or remained the same for each shelf.

# ** Maintain the same format as the input **
# ** Example Output **
# - Shelf 1: Increased (1 → 2)
# - Shelf 2: Decreased (3 → 1)
# - Shelf 3: Same (2 → 2)

# <|im_end|>
# """


ANALYZE_PROMPT = """
<|im_start|>
Two sets of item count data for a shelf is provided.  
The first set represents the previous status, and the second set represents the current status.  
Based on this data and the rules, please send an alert to the user.
Send alerts strictly based on rules, and from left to right of the shelf image.
Also, any number of items above 2 is an error so simply count it as 2 also.

** Rules **
1. If item count is 1, alert "Might need re-stocking"
2. If current item count is 0, alert "No items left. Must re-stock!"
3. If current item count is 2 or more and previous was 0 or 1, alert "Items re-stocked"
4. If current item count is 2 and previous was 2, alert "nothing changed"

** Output Format **
Might need re-stocking \n


<|im_end|>
"""



# ### 한국어 버전
# ANALYZE_PROMPT = """
# <|im_start|>
#     각 선반에 있는 물품 수량에 대한 두 개의 데이터가 주어집니다.  
#     첫 번째 데이터는 5분 전의 정보이고, 두 번째 데이터는 현재 정보입니다.  
#     이 데이터를 바탕으로 물품 수량의 변화를 간단히 분석해 주세요.  
#     각 선반마다 물품이 증가했는지, 감소했는지를 알려주세요.

#     **출력은 입력과 동일한 규격을 유지하시오**
#     ** 출력 예시 **
#     - 1 층: 증가 (1개 -> 2개)
#     - 2 층: 감소 (3개 -> 1개)
#     - 3 층: 동일 (2개 -> 2개)
#     - 4 층: 증가 (2개 -> 6개)

# <|im_end|>

# """