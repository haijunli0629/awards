#!/usr/bin/env python
# coding: utf-8

import logging

import yaml

from awards.rf.core.rf_img import awards.rfBasicImg
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)


class AggregateInputData:
    """ binary classification image dataframes, extended from awards.rfBasicImg with idx and name """

    def __init__(self, ids=None, names=None, df_pred=None, df_prob=None, df_prob_se=None, df_mask=None):
        self.ids = ids  # ids are used as the final output class
        self.names = names  # class names are the column names used for df
        self.df_pred = df_pred
        self.df_prob = df_prob
        self.df_prob_se = df_prob_se
        self.df_mask = df_mask

    def __repr__(self):
        return "AggregateInputData(ids=%s, names=%s, df_pred=%s, df_prob=%s, df_prob_se=%s)" % \
               (self.ids, self.names, str(self.df_pred.shape), str(self.df_prob.shape), str(self.df_prob_se.shape))

    def __str__(self):
        return "AggregateInputData(ids=%s, names=%s, df_pred=%s, df_prob=%s, df_prob_se=%s)" % \
               (self.ids, self.names, str(self.df_pred.shape), str(self.df_prob.shape), str(self.df_prob_se.shape))


class RfBinaryImg(RfBasicImg):
    """ binary classification image, extended from awards.rfBasicImg with idx and name """

    def __init__(self, idx=None, name=None, pred_file=None, prob_file=None, prob_se_file=None):
        super().__init__(pred_file, prob_file, prob_se_file)
        self.idx = idx
        self.name = name

    def __repr__(self):
        return "BinaryImg(idx=%s, name=%s, pred_file=%s, prob_file=%s, prob_se_file=%s)" % \
               (self.idx, self.name, self.pred_file, self.prob_file, self.prob_se_file)

    def __str__(self):
        return "BinaryImg(idx=%s, name=%s, pred_file=%s, prob_file=%s, prob_se_file=%s)" % \
               (self.idx, self.name, self.pred_file, self.prob_file, self.prob_se_file)


class RfAggregateImg(RfBasicImg):
    """ aggregated classification image, extended from awards.rfBasicImg with pred_stat_csv_file """

    def __init__(self, pred_file=None, prob_file=None, prob_se_file=None, mask_file=None):
        super().__init__(pred_file, prob_file, prob_se_file)
        self.mask_file = mask_file

    def __repr__(self):
        return "AggregateImg(pred_file=%s, prob_file=%s, prob_se_file=%s, mask_file:%s)" % \
               (self.pred_file, self.prob_file, self.prob_se_file, self.mask_file)

    def __str__(self):
        return "AggregateImg(pred_file=%s, prob_file=%s, prob_se_file=%s, mask_file:%s)" % \
               (self.pred_file, self.prob_file, self.prob_se_file, self.mask_file)


class AggParameters:

    def __init__(self, yml):
        self.params = None
        self.tile = None
        self.binary_classes = []
        self.aggregate_class = None
        self.reference_tif = None

        with open(yml, 'r') as f:
            params = yaml.safe_load(f)
            self.params = params
            logger.debug("agg params: %s" % args_util.pretty_dict(params))

        # tile
        self.tile = params['tile']

        # input binary classes
        bin_dic = params['binary_class']
        ids = []
        names = []
        for i in range(0, len(bin_dic), 1):
            item = bin_dic[i]
            idx = item['idx']
            name = item['name']
            if idx in ids:
                raise ValueError("repeated idx: %s" % idx)
            else:
                ids.append(idx)
            if name in names:
                raise ValueError("repeated name: %s" % name)
            else:
                names.append(name)

            prob_file = item['prob_file']
            prob_se_file = item['prob_se_file']
            if not file_util.exists(prob_file):
                raise ValueError("input file not exists: %s" % prob_file)
            if not file_util.exists(prob_se_file):
                raise ValueError("input file not exists: %s" % prob_se_file)
            binary_class = RfBinaryImg(idx, name, pred_file=None, prob_file=prob_file, prob_se_file=prob_se_file)
            self.binary_classes.append(binary_class)

        self.reference_tif = self.binary_classes[0].prob_file

        # output class
        agg_dict = params['aggregate_class']
        self.aggregate_class = RfAggregateImg(pred_file=None,
                                              prob_file=agg_dict['prob_file'],
                                              prob_se_file=agg_dict['prob_se_file'],
                                              mask_file=agg_dict['mask_file'])

    def __repr__(self):
        return args_util.pretty_dict(self.params)

    def __str__(self):
        return args_util.pretty_dict(self.params)



