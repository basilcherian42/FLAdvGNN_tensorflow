from layers import GraphConvolution, GraphConvolutionSparse, InnerProductDecoder
import tensorflow.compat.v1 as tf
import numpy as np
flags = tf.app.flags
FLAGS = flags.FLAGS


def keras_dense(inputs, units, activation=None, name=None):
    layer = tf.keras.layers.Dense(units=units, activation=activation, name=name)
    return layer(inputs)


def as_list(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def privacy_attr_to_tensor(privacy_attr):
    if isinstance(privacy_attr, (list, tuple)):
        privacy_blocks = [np.asarray(block, dtype=np.float32) for block in privacy_attr]
        return tf.constant(np.concatenate(privacy_blocks, axis=1), dtype=tf.float32)
    return tf.constant(np.asarray(privacy_attr, dtype=np.float32), dtype=tf.float32)

class Model(object):
    def __init__(self, **kwargs):
        allowed_kwargs = {'name', 'logging'}
        for kwarg in kwargs.keys():
            assert kwarg in allowed_kwargs, 'Invalid keyword argument: ' + kwarg

        for kwarg in kwargs.keys():
            assert kwarg in allowed_kwargs, 'Invalid keyword argument: ' + kwarg
        name = kwargs.get('name')
        if not name:
            name = self.__class__.__name__.lower()
        self.name = name

        logging = kwargs.get('logging', False)
        self.logging = logging

        self.vars = {}

    def _build(self):
        raise NotImplementedError

    def build(self):
        """ Wrapper for _build() """
        with tf.variable_scope(self.name):
            self._build()
        variables = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope=self.name)
        self.vars = {var.name: var for var in variables}

    def fit(self):
        pass

    def predict(self):
        pass


class APGE(Model):
    #def __init__(self, placeholders, num_features, features_nonzero, privacy_attr,dim_attr, **kwargs):
    def __init__(self, placeholders, num_features, features_nonzero, privacy_attr,dim_attr, name, **kwargs):
        #super(APGE, self).__init__(name=name, **kwargs)
        super(APGE, self).__init__(name=name, **kwargs)

        self.inputs = placeholders['features']
        self.input_dim = num_features
        self.features_nonzero = features_nonzero
        self.adj = placeholders['adj']
        self.dropout = placeholders['dropout']
        self.sample = placeholders['sample']
        self.privacy_attr = privacy_attr
        self.dim_attr = dim_attr

        '''
        print(str(self.name)+' initialized!')
        print("All trainable variables:")
        for var in tf.trainable_variables():
            print(var.name)
        '''
        
        self.build()
        

    def _build(self):

        #with tf.variable_scope('Encoder', reuse=None):
        with tf.variable_scope('Encoder', reuse=None):
            
            self.hidden1_layer = GraphConvolutionSparse(input_dim=self.input_dim,
                                                  output_dim=FLAGS.hidden1,
                                                  adj=self.adj,
                                                  features_nonzero=self.features_nonzero,
                                                  act=tf.nn.relu,
                                                  dropout=self.dropout,
                                                  logging=self.logging,
                                                  name='e_dense_1')
            self.hidden1 = self.hidden1_layer(self.inputs)
            
            '''
            self.hidden1 = GraphConvolutionSparse(input_dim=self.input_dim,
                                                  output_dim=FLAGS.hidden1,
                                                  adj=self.adj,
                                                  features_nonzero=self.features_nonzero,
                                                  act=tf.nn.relu,
                                                  dropout=self.dropout,
                                                  logging=self.logging,
                                                  name='e_dense_1')(self.inputs)
            '''
                                                  
                                                  
            #self.noise = gaussian_noise_layer(self.hidden1, 0.1)
            
            
            self.embeddings_layer = GraphConvolution(input_dim=FLAGS.hidden1,
                                           output_dim=FLAGS.hidden2,
                                           adj=self.adj,
                                           act=lambda x: x,
                                           dropout=self.dropout,
                                           logging=self.logging,
                                           name='e_dense_2')
            self.embeddings = self.embeddings_layer(self.hidden1)
            
            '''
            self.embeddings = GraphConvolution(input_dim=FLAGS.hidden1,
                                           output_dim=FLAGS.hidden2,
                                           adj=self.adj,
                                           act=lambda x: x,
                                           dropout=self.dropout,
                                           logging=self.logging,
                                           name='e_dense_2')(self.hidden1)
            '''

            self.z_mean = self.embeddings
            self.embeddings = tf.identity(self.embeddings, name="emb")
            self.embeddings_long = keras_dense(
                self.embeddings,
                units=64,
                activation=tf.nn.relu,
                name='dense'
            )
            self.embeddings_concat = tf.concat(
                [privacy_attr_to_tensor(self.privacy_attr), self.embeddings_long],
                1
            )

            


            self.reconstructions = InnerProductDecoder(input_dim=FLAGS.hidden2,
                                          act=lambda x: x,
                                          logging=self.logging)(self.embeddings_concat)
            if self.dim_attr[0] > 0:
                self.attr_logits = keras_dense(
                    self.embeddings_concat,
                    units=self.dim_attr[0],
                    name='dense_1'
                )
            else:
                self.attr_logits = None
            privacy_dims = as_list(self.dim_attr[1])
            self.pri_logits = [
                dense(self.embeddings_long, 64, privacy_dim, name='pri_den_{}'.format(index))
                for index, privacy_dim in enumerate(privacy_dims)
            ]

        '''
        print(str(self.name)+' built!')
        print("All trainable variables:")
        for var in tf.trainable_variables():
            print(var.name)
        '''

    def print_weights(self,session):
        hidden1_weights = self.hidden1_layer.vars['weights']
        hidden2_weights = self.embeddings_layer.vars['weights']
        weights_value1 = hidden1_weights.eval(session)
        weights_value2 = hidden2_weights.eval(session)
        print('weights of hidden layer 1: ')
        print(weights_value1)
        print('weights of hidden layer 2:')
        print(weights_value2)
    
    def get_weights(self,session):
        """Get weight matrix of hidden1/hidden2（self.hidden1/self.embeddings)"""
        #print(self.hidden1['weights'])
        #print(self.embeddings)
        #hidden1_weights = self.hidden1.vars['weights']
        #hidden2_weights = self.embeddings.vars['weights']
        hidden1_weights = self.hidden1_layer.vars['weights']
        #print(str(self.hidden1_layer.vars['weights']))
        hidden2_weights = self.embeddings_layer.vars['weights']
        #print(str(self.embeddings_layer.vars['weights']))

        #print(str(session))
        weights_value1 = hidden1_weights.eval(session)
        '''
        print('weights of hidden layer 1: ')
        print(weights_value1)
        '''
        weights_value2 = hidden2_weights.eval(session)
        '''
        print('weights of hidden layer 2:')
        print(weights_value2)
        '''
        
        return weights_value1, weights_value2

    def update_weights(self, new_hidden1_weights, new_hidden2_weights, session):
        """update weight matrix of hidden1/hidden2"""
        update_hidden1 = tf.assign(self.hidden1_layer.vars['weights'], new_hidden1_weights)
        update_hidden2 = tf.assign(self.embeddings_layer.vars['weights'], new_hidden2_weights)

        session.run([update_hidden1, update_hidden2])

        #self.get_weights(session)
        
        #return update_hidden1, update_hidden2

    def get_encoder_variables_values(self, sess, scope_name="global/Encoder"):
        """
        get and return all variable values within Encoder scope

        :param sess: tf.Session, current TensorFlow session
        :param scope_name: str, scope name，"Encoder" by default
        :return: dict, include Encoder dict。
        """
    
        encoder_vars = [var for var in tf.global_variables() if scope_name in var.name]
    
        encoder_values = {var.name: sess.run(var) for var in encoder_vars}
        return encoder_values

    def get_weights2(self, sess):
        """
        Get the weights of the discriminator model.
        :param sess: TensorFlow session
        :return: Dictionary of weights and biases
        """
        weights = {}
        print(self.name)
        with tf.variable_scope(self.name + '/Encoder', reuse=True):
            available_vars = {var.name.split(self.name + '/Encoder/', 1)[-1].split(':')[0]: var
                              for var in tf.global_variables()
                              if var.name.startswith(self.name + '/Encoder/')}
            weights['e_dense_1_vars_weights'] = (self.hidden1_layer.vars['weights']).eval(sess)
            weights['e_dense_2_vars_weights'] = (self.embeddings_layer.vars['weights']).eval(sess)

            if "dense/kernel" in available_vars:
                weights['dense_kernel'] = sess.run(available_vars["dense/kernel"])
                weights['dense_bias'] = sess.run(available_vars["dense/bias"])
            if "dense_1/kernel" in available_vars:
                weights['dense_1_kernel'] = sess.run(available_vars["dense_1/kernel"])
                weights['dense_1_bias'] = sess.run(available_vars["dense_1/bias"])
            for key, variable in available_vars.items():
                if key.startswith("pri_den_"):
                    weights[key.replace('/', '_')] = sess.run(variable)
            if "pri_den/weights" in available_vars:
                weights['pri_den_weights'] = sess.run(available_vars["pri_den/weights"])
                weights['pri_den_bias'] = sess.run(available_vars["pri_den/bias"])
        return weights

    def update_weights2(self, sess, new_weights):
        """
        Update the weights of the discriminator model.
        :param sess: TensorFlow session
        :param new_weights: Dictionary of new weights and biases
        """
        with tf.variable_scope(self.name + '/Encoder', reuse=True):
            available_vars = {var.name.split(self.name + '/Encoder/', 1)[-1].split(':')[0]: var
                              for var in tf.global_variables()
                              if var.name.startswith(self.name + '/Encoder/')}
            if 'dense_kernel' in new_weights:
                sess.run(available_vars["dense/kernel"].assign(new_weights['dense_kernel']))
                sess.run(available_vars["dense/bias"].assign(new_weights['dense_bias']))
            if 'dense_1_kernel' in new_weights:
                sess.run(available_vars["dense_1/kernel"].assign(new_weights['dense_1_kernel']))
                sess.run(available_vars["dense_1/bias"].assign(new_weights['dense_1_bias']))
            for key, value in new_weights.items():
                if key.startswith('pri_den_'):
                    variable_key = key.replace('_weights', '/weights').replace('_bias', '/bias')
                    if variable_key in available_vars:
                        sess.run(available_vars[variable_key].assign(value))
            if 'pri_den_weights' in new_weights:
                sess.run(tf.get_variable("pri_den/weights").assign(new_weights['pri_den_weights']))
                sess.run(tf.get_variable("pri_den/bias").assign(new_weights['pri_den_bias']))
            
        sess.run(tf.assign(self.hidden1_layer.vars['weights'], new_weights['e_dense_1_vars_weights']))
        sess.run(tf.assign(self.embeddings_layer.vars['weights'], new_weights['e_dense_2_vars_weights']))


    def get_weights3(self, sess):
        """
        get all weights of model
        
        """
        weights = {}
        for var in self.vars.values():
            if "/Encoder" in var.name:
                weights[var.name] = sess.run(var)
        return weights

    def update_weights3(self, sess, new_weights):
        
        ops = []
        for var_name, value in new_weights.items():
            if var_name in self.vars:
                op = tf.assign(self.vars[var_name], value)
                ops.append(op)
        sess.run(ops)
    
                

def dense(x, n1, n2, name):
    """
    Used to create a dense layer.
    :param x: input tensor to the dense layer
    :param n1: no. of input neurons
    :param n2: no. of output neurons
    :param name: name of the entire dense layer.i.e, variable scope name.
    :return: tensor with shape [batch_size, n2]
    """
    with tf.variable_scope(name, reuse= tf.AUTO_REUSE):
        # np.random.seed(1)
        tf.set_random_seed(1)
        weights = tf.get_variable("weights", shape=[n1, n2],
                                  initializer=tf.random_normal_initializer(mean=0., stddev=0.01))
        bias = tf.get_variable("bias", shape=[n2], initializer=tf.constant_initializer(0.0))
        out = tf.add(tf.matmul(x, weights), bias, name='matmul')
        return out


class Discriminator(Model):
    #def __init__(self, **kwargs):
    def __init__(self, name, **kwargs):
        super(Discriminator, self).__init__(name=name,**kwargs)
        #super(APGE, self).__init__(name=name, **kwargs)
        self.act = tf.nn.relu
        
        print(name+' discriminator initialized!')

    def construct(self, inputs, reuse = False):
        # with tf.name_scope('Discriminator'):
        # with tf.variable_scope('Discriminator'):
        with tf.variable_scope(self.name+'/Discriminator'):
            if reuse:
                tf.get_variable_scope().reuse_variables()
            # np.random.seed(1)
            tf.set_random_seed(1)
            dc_den1 = tf.nn.relu(dense(inputs, FLAGS.hidden2, FLAGS.hidden3, name='dc_den1'))
            dc_den2 = tf.nn.relu(dense(dc_den1, FLAGS.hidden3, FLAGS.hidden4, name='dc_den2'))
            output = dense(dc_den2, FLAGS.hidden4, 1, name='dc_output')

            print(str(self.name)+' discriminator constructed!')
            
            return output

    def get_weights(self, sess):
        """
        Get the weights of the discriminator model.
        :param sess: TensorFlow session
        :return: Dictionary of weights and biases
        """
        weights = {}
        with tf.variable_scope(self.name + '/Discriminator', reuse=True):
            # Retrieve weights for each layer
            weights['dc_den1_weights'] = sess.run(tf.get_variable("dc_den1/weights"))
            weights['dc_den1_bias'] = sess.run(tf.get_variable("dc_den1/bias"))
            weights['dc_den2_weights'] = sess.run(tf.get_variable("dc_den2/weights"))
            weights['dc_den2_bias'] = sess.run(tf.get_variable("dc_den2/bias"))
            weights['dc_output_weights'] = sess.run(tf.get_variable("dc_output/weights"))
            weights['dc_output_bias'] = sess.run(tf.get_variable("dc_output/bias"))
        return weights

    def update_weights(self, sess, new_weights):
        """
        Update the weights of the discriminator model.
        :param sess: TensorFlow session
        :param new_weights: Dictionary of new weights and biases
        """
        with tf.variable_scope(self.name + '/Discriminator', reuse=True):
            # Assign new values to weights for each layer
            sess.run(tf.get_variable("dc_den1/weights").assign(new_weights['dc_den1_weights']))
            sess.run(tf.get_variable("dc_den1/bias").assign(new_weights['dc_den1_bias']))
            sess.run(tf.get_variable("dc_den2/weights").assign(new_weights['dc_den2_weights']))
            sess.run(tf.get_variable("dc_den2/bias").assign(new_weights['dc_den2_bias']))
            sess.run(tf.get_variable("dc_output/weights").assign(new_weights['dc_output_weights']))
            sess.run(tf.get_variable("dc_output/bias").assign(new_weights['dc_output_bias']))

   
def gaussian_noise_layer(input_layer, std):
    noise = tf.random_normal(shape=tf.shape(input_layer), mean=0.0, stddev=std, dtype=tf.float32)
    return input_layer + noise       
