import tensorflow.compat.v1 as tf
import numpy as np

def weight_variable_glorot(input_dim, output_dim, name=""): 
    #初始化一个权重变量,该函数接受三个参数,name: 权重变量的名称（可选参数，默认为空字符串）
    
    """Create a weight variable with Glorot & Bengio (AISTATS 2010)
    initialization.
    """
    #Glorot初始化的基本思想是让权重初始化的方差保持不变，以避免前向传播和反向传播时的梯度消失或爆炸
    init_range = np.sqrt(6.0 / (input_dim + output_dim))#公式中的6.0是一个经验值，用于调整初始化范围
    initial = tf.random_uniform([input_dim, output_dim], minval=-init_range, #使用TensorFlow的tf.random_uniform函数生成一个[input_dim, output_dim]形状的随机均匀分布的张量，用作初始权重矩阵
                                maxval=init_range, dtype=tf.float32)
    '''
    print('Create a weight variable with Glorot & Bengio')
    print(initial)
    with tf.Session() as sess:
        # 需要初始化全局变量
        sess.run(tf.global_variables_initializer())
        # 通过 sess.run() 来获取 initial 的值
        initial_value = sess.run(initial)
        print(initial_value)
    '''
    
    return tf.Variable(initial, name=name) 
    #创建一个TensorFlow变量tf.Variable，并将生成的初始权重矩阵initial作为其初始值，它是一个可训练的张量。
    #在深度学习模型的训练过程中，变量的值会被不断更新。
    #给这个变量一个名称name（如果提供了的话），否则将使用默认的名称。
