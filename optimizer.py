import tensorflow.compat.v1 as tf
import numpy as np

flags = tf.app.flags
FLAGS = flags.FLAGS


def as_list(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]

class OptimizerAE(object):
    def __init__(self, preds, labels, pos_weight, norm, d_real, d_fake,pred_attrs,attr_labels_list,sample_list, scope_name):
        with tf.variable_scope(scope_name):
            attr_preds_list = pred_attrs
            preds_sub = preds
            labels_sub = labels
            utility_labels = attr_labels_list[0]
            sample_mask = tf.reshape(tf.cast(sample_list, tf.float32), [-1])
    
            self.real = d_real
    
            # Discrimminator Loss
            self.dc_loss_real = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.ones_like(self.real), logits=self.real,name='dclreal'))
    
            self.dc_loss_fake = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.zeros_like(d_fake), logits=d_fake,name='dcfake'))
            self.dc_loss = self.dc_loss_fake + self.dc_loss_real
    
            # Generator loss
            generator_loss = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.ones_like(d_fake), logits=d_fake, name='gl'))
    
    
    
            self.link_cost = norm * tf.reduce_mean(tf.nn.weighted_cross_entropy_with_logits(logits=preds_sub, targets=labels_sub, pos_weight=pos_weight))
            
            
            if utility_labels is None or attr_preds_list[0] is None:
                self.attr_loss = tf.constant(0.0, dtype=tf.float32)
            else:
                self.attr_loss = tf.losses.softmax_cross_entropy(logits= tf.cast(attr_preds_list[0],tf.float32),
                                                                  onehot_labels=utility_labels,
                                                                  reduction = tf.losses.Reduction.NONE)
                mask_attr = np.sum(utility_labels,axis = 1)
                self.attr_loss = tf.multiply(self.attr_loss, sample_mask)
                self.attr_loss = tf.reduce_mean(tf.multiply(self.attr_loss,mask_attr))
    
            
            
            
            privacy_logits_list = as_list(attr_preds_list[1])
            privacy_labels_list = as_list(attr_labels_list[1])
            privacy_losses = []
            for privacy_logits, privacy_labels in zip(privacy_logits_list, privacy_labels_list):
                privacy_loss = tf.losses.softmax_cross_entropy(
                    logits=tf.cast(privacy_logits, tf.float32),
                    onehot_labels=privacy_labels,
                    reduction=tf.losses.Reduction.NONE
                )
                mask_attr = np.sum(privacy_labels, axis=1)
                privacy_loss = tf.multiply(privacy_loss, sample_mask)
                privacy_loss = tf.reduce_mean(tf.multiply(privacy_loss, mask_attr))
                privacy_losses.append(privacy_loss)

            if len(privacy_losses) == 3:
                privacy_weights = [
                    FLAGS.pri_gender_weight,
                    FLAGS.pri_age_weight,
                    FLAGS.pri_occ_weight,
                ]
            else:
                privacy_weights = [1.0] * len(privacy_losses)

            weighted_privacy_losses = [
                weight * privacy_loss
                for weight, privacy_loss in zip(privacy_weights, privacy_losses)
            ]
            self.pri_loss = tf.add_n(weighted_privacy_losses) / float(sum(privacy_weights))
            
            self.attr_cost =  FLAGS.uti_attr_weight*self.attr_loss - (FLAGS.pri_weight * self.pri_loss)
            
            self.cost = self.attr_cost + FLAGS.link_weight * self.link_cost
            
            
            
            
            self.generator_loss = generator_loss + self.cost
            
    
            all_variables = tf.trainable_variables()
            
            
            dc_var = [var for var in all_variables if 'dc_' in var.name and scope_name in var.name]
            en_var = [var for var in all_variables if 'e_' in var.name and scope_name in var.name]
            pri_var = [var for var in all_variables if 'pri_' in var.name and scope_name in var.name]
            all_rm_pri = [x for x in all_variables if x not in pri_var and scope_name in x.name]

            
            print('Optimizer Variables!')

            print('dc_var:')
            for var in dc_var:
                print(var.name)
            
            print('en_var:')
            for var in en_var:
                print(var.name)

            print('pri_var:')
            for var in pri_var:
                print(var.name)

            print('all_rm_pri:')
            for var in all_rm_pri:
                print(var.name)
            
            

            #print(dc_var,en_var,pri_var,all_rm_pri)
            
            self.O_optimizer = tf.train.AdamOptimizer(learning_rate=FLAGS.learning_rate)  # Adam Optimizer
            self.O_opt_op = self.O_optimizer.minimize(self.cost,var_list=all_rm_pri)
            #self.O_grads_vars = self.O_optimizer.compute_gradients(self.generator_loss)
            
            self.A_optimizer = tf.train.AdamOptimizer(learning_rate=FLAGS.learning_rate)  # Adam Optimizer
            self.A_opt_op = self.A_optimizer.minimize(self.pri_loss,var_list=pri_var)
            #self.A_grads_vars = self.A_optimizer.compute_gradients(self.attr2_loss)
    
            #print(str(tf.get_variable_scope())+' Optimizer')
    
            
            with tf.variable_scope(tf.get_variable_scope()):
                #print(str(tf.get_variable_scope())+' discriminator_optimizer')
                self.discriminator_optimizer = tf.train.AdamOptimizer(learning_rate=FLAGS.discriminator_learning_rate,
                                                                 beta1=0.9, name='adam1').minimize(self.dc_loss,
                                                                                                   var_list=dc_var) 
                #print(str(tf.get_variable_scope())+' generator_optimizer')
                self.generator_optimizer = tf.train.AdamOptimizer(learning_rate=FLAGS.discriminator_learning_rate,
                                                             beta1=0.9, name='adam2').minimize(self.generator_loss, 
                                                                                               var_list=en_var)
            

#print(tf.get_variable_scope())
