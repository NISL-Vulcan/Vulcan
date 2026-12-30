import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from transformers import RobertaForSequenceClassification
from vulcan.framework.models.modules.transformers.transformers import *

class RobertaClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.out_proj = nn.Linear(config.hidden_size, 2)

    def forward(self, features, **kwargs):
        x = features[:, 0, :]  # take <s> token (equiv. to [CLS])
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x
        
class LineVul(RobertaForSequenceClassification):   
    def __init__(self, encoder, config, tokenizer, args):
        
        from types import SimpleNamespace
        args = SimpleNamespace(**args)
        self.args = args
        
        config_class, model_class, tokenizer_class = MODEL_CLASSES[tokenizer]
        config = config_class.from_pretrained(args.config_name if args.config_name else args.model_name_or_path,
                                             )#cache_dir=args.cache_dir if args.cache_dir else None)
        config.num_labels = 1
        super(LineVul, self).__init__(config=config)
                
        # Use the configured backbone (e.g. microsoft/codebert-base vs
        # microsoft/graphcodebert-base) so the "representation effect"
        # comparison is real, instead of always loading codebert-base.
        backbone = getattr(args, "model_name_or_path", None) or 'microsoft/codebert-base'
        # Optional efficient attention backend (PyTorch native
        # scaled-dot-product / FlashAttention) via attn_implementation. Opt-in;
        # falls back to the default (eager) if the transformers/model build does
        # not support it, so existing runs are unchanged.
        attn_impl = getattr(args, "attn_implementation", None)
        if attn_impl:
            try:
                encoder = model_class.from_pretrained(backbone, config=config,
                                                      attn_implementation=attn_impl)
                print(f"[perf] attn_implementation = {attn_impl}")
            except (TypeError, ValueError, ImportError) as e:
                print(f"[perf] attn_implementation={attn_impl} unavailable ({e}); using eager")
                encoder = model_class.from_pretrained(backbone, config=config)
        else:
            encoder = model_class.from_pretrained(backbone, config=config)
        tokenizer = tokenizer_class.from_pretrained(backbone)
        
        
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.classifier = RobertaClassificationHead(config)
        self.args = args
    
        
    def forward(self, input_embed=None, labels=None, output_attentions=False, input_ids=None):
        if output_attentions:
            if input_ids is not None:
                outputs = self.encoder.roberta(input_ids, attention_mask=input_ids.ne(1), output_attentions=output_attentions)
            else:
                outputs = self.encoder.roberta(inputs_embeds=input_embed, output_attentions=output_attentions)
            attentions = outputs.attentions
            last_hidden_state = outputs.last_hidden_state
            logits = self.classifier(last_hidden_state)
            prob = torch.softmax(logits, dim=-1)
            if labels is not None:
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits, labels)
                return loss, prob, attentions
            else:
                return prob, attentions
        else:
            if input_ids is not None:
                outputs = self.encoder.roberta(input_ids, attention_mask=input_ids.ne(1), output_attentions=output_attentions)[0]
            else:
                input_ids = input_embed.long()
                outputs = self.encoder.roberta(input_ids=input_ids, attention_mask=input_ids.ne(1), output_attentions=output_attentions)[0]
            '''
            if input_ids is not None:
                #need fix.
                outputs = self.encoder.roberta(input_ids, attention_mask=input_ids.ne(1), output_attentions=output_attentions)[0]
            else:
                input_ids = input_embed.long()
                outputs = self.encoder.roberta(input_ids=input_ids, output_attentions=output_attentions)
                #outputs = self.encoder.roberta(inputs_embeds=input_embed, output_attentions=output_attentions)#[0]
            '''
            logits = self.classifier(outputs)
            prob = torch.softmax(logits, dim=-1)
            if labels is not None:
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits, labels)
                return loss, prob
            else:
                return logits  # the loss and Metrics apply softmax themselves
