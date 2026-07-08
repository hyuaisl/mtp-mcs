import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.optimize import curve_fit

def save_asymptote_graph(save_dir: str, filename: str):
    # 1. 대상 폴더가 없으면 생성
    os.makedirs(save_dir, exist_ok=True)
    
    # 2. 데이터 준비
    heads = np.array([1, 2, 3, 4])
    book = np.array([1.0, 0.87, 0.69, 0.53])
    code = np.array([1.0, 0.94, 0.84, 0.72])
    wiki = np.array([1.0, 0.88, 0.69, 0.55])

    def calculate_mtp_probs(C, k, max_heads=100):
        x = np.arange(1, max_heads + 1)

        # a_k = C + (1-C) * exp(-k * (x-1))
        a_values = C + (1 - C) * np.exp(-k * (x - 1))

        # p_k = a_1 * a_2 * ... * a_k
        p_values = np.cumprod(a_values)

        return a_values, p_values 
    C_robot = 0.85
    k_robot = 0.15
    robot_a, robot_p = calculate_mtp_probs(C_robot, k_robot)
    print(f"robot a_values : {robot_a}")
    print(f"robot p_values : {robot_p}")

    C_chat = 0.98
    k_chat = 0.05
    chat_a, chat_p = calculate_mtp_probs(C_chat, k_chat)
    print(f"chat a_values : {chat_a}")
    print(f"chat p_values : {chat_p}")

    C_byte = 0.9400
    k_byte = 2.3592
    byte_a, byte_p = calculate_mtp_probs(C_byte, k_byte)
    print(f"byte a_values : {byte_a}")
    print(f"byte p_values : {byte_p}")

    C_code = 0.7297
    k_code = 0.2504
    code_a, code_p = calculate_mtp_probs(C_code, k_code)
    print(f"code a_values : {code_a}")
    print(f"code p_values : {code_p}")

    C_book = 0.7309
    k_book = 0.6869
    book_a, book_p = calculate_mtp_probs(C_book, k_book)
    print(f"book a_values : {book_a}")
    print(f"book p_values : {book_p}") 

    accuracy = book

    # p_k / p_{k-1} = a_k
    a_values = np.zeros_like(accuracy, dtype=float)
    a_values[0] = accuracy[0]
    a_values[1:] = accuracy[1:] / accuracy[:-1]

    def a_model(x_array, C, k):
        return C + (1 - C) * np.exp(-k * (x_array - 1))

    popt, pcov = curve_fit(
        a_model,
        heads,
        a_values,
        bounds=([0.0, 0.0], [1.0, np.inf]),
        p0=[0.7, 0.5]
    )

    C, k = popt

    print(f"추정된 식: a(x) = {C:.4f} + (1-{C:.4f}) * e^(-{k:.4f} * (x-1))")
    print(f"C 값: {C:.4f}")
    print(f"k 값: {k:.4f}")


if __name__ == '__main__':
    # 원하는 저장 경로와 파일명을 입력하세요.
    save_asymptote_graph('results/tasks', 'accuracy_decay_asymptote.png')
