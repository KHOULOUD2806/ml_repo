# xml_templates.py
"""
XML Templates for Label Studio Labeling Interfaces
Duplicate detection template with Repeater and CSS styles
Imported from label_studio_template.xml
"""

DUPLICATE_DETECTION_XML = """
<View>
  <Style>
    .header-text {
      font-size: 12px;
      font-weight: normal;
      margin-bottom: 25px;
      padding: 15px;
      background-color: #f9f9f9;
      border: 1px solid #e0e0e0;
      border-radius: 5px;
      white-space: pre-wrap;
      font-family: monospace;
      max-height: 300px;
      overflow-y: auto;
      line-height: 1.6;
      color: #555;
    }
    .row-container {
      margin-bottom: 25px;
      padding: 15px;
      border: 1px solid #e0e0e0;
      border-radius: 8px;
      background-color: #ffffff;
    }
    .text-pair-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 20px;
      margin-bottom: 15px;
    }
    .option-container {
      display: flex;
      flex-direction: column;
    }
    .option-label {
      font-weight: 600;
      color: #666;
      margin-bottom: 8px;
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }
    .text-display {
      padding: 15px;
      border: 2px solid #d0d0d0;
      border-radius: 8px;
      background-color: #fafafa;
      min-height: 100px;
      max-height: 400px;
      overflow-y: auto;
      white-space: pre-wrap;
      word-wrap: break-word;
      font-size: 13px;
      line-height: 1.6;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, monospace;
      color: #333;
      margin-bottom: 10px;
    }
    .field-label {
      font-weight: 700;
      color: #333;
      margin-bottom: 15px;
      font-size: 14px;
      padding: 10px;
      background-color: #e8f4f8;
      border-left: 4px solid #2196F3;
      border-radius: 4px;
      font-family: monospace;
    }
    .checkbox-container {
      display: flex;
      align-items: center;
      padding: 10px;
      border: 2px solid #d0d0d0;
      border-radius: 6px;
      background-color: #ffffff;
      cursor: pointer;
      transition: all 0.2s ease;
    }
    .checkbox-container:hover {
      border-color: #90CAF9;
      background-color: #f5f9ff;
    }
    .htx-choice {
      margin: 0 !important;
      padding: 10px !important;
    }
    .htx-choice input[type="checkbox"] {
      margin-right: 10px !important;
    }
    .htx-choice_selected .checkbox-container {
      border-color: #2196F3 !important;
      border-width: 2px !important;
      background-color: #E3F2FD !important;
    }
  </Style>
  <!-- Common header text -->
  <View style="margin-bottom: 25px;">
    <Header value="Context Information" style="font-size: 16px; font-weight: bold; margin-bottom: 10px; color: #333;"/>
    <View className="header-text">
      <Text name="common_text" value="$common_text"/>
    </View>
  </View>
  <!-- Repeater for text pairs -->
  <Repeater on="$text_pairs" indexFlag="{{idx}}">
    <View className="row-container">
      <Header value="Field: $text_pairs[{{idx}}].field" className="field-label"/>
      
      <View className="text-pair-grid">
        <!-- Option A -->
        <View className="option-container">
          <Header value="Option A" className="option-label"/>
          <View className="text-display" style="max-height: 600px; overflow-y: auto;">
            <!-- Display all images if images_a array exists and is not empty -->
            <Repeater on="$text_pairs[{{idx}}].images_a" indexFlag="{{img_idx}}">
              <View style="margin-bottom: 15px; border: 1px solid #ddd; border-radius: 5px; padding: 5px;">
                <Image name="image_a_{{idx}}_{{img_idx}}" value="$text_pairs[{{idx}}].images_a[{{img_idx}}]" zoom="true" maxWidth="100%" style="max-height: 250px; object-fit: contain; display: block;"/>
              </View>
            </Repeater>
            <!-- Display text only if images_a array is empty (for non-image fields) -->
            <Text name="text_a_{{idx}}" value="$text_pairs[{{idx}}].text_a" granularity="word" style="font-size: 11px; color: #777; margin-top: 10px;"/>
          </View>
          <Choices name="selection_a_{{idx}}" toName="text_a_{{idx}}" choice="single" layout="vertical">
            <Choice value="select_a">Select Option A</Choice>
          </Choices>
        </View>
        
        <!-- Option B -->
        <View className="option-container">
          <Header value="Option B" className="option-label"/>
          <View className="text-display" style="max-height: 600px; overflow-y: auto;">
            <!-- Display all images if images_b array exists and is not empty -->
            <Repeater on="$text_pairs[{{idx}}].images_b" indexFlag="{{img_idx}}">
              <View style="margin-bottom: 15px; border: 1px solid #ddd; border-radius: 5px; padding: 5px;">
                <Image name="image_b_{{idx}}_{{img_idx}}" value="$text_pairs[{{idx}}].images_b[{{img_idx}}]" zoom="true" maxWidth="100%" style="max-height: 250px; object-fit: contain; display: block;"/>
              </View>
            </Repeater>
            <!-- Display text only if images_b array is empty (for non-image fields) -->
            <Text name="text_b_{{idx}}" value="$text_pairs[{{idx}}].text_b" granularity="word" style="font-size: 11px; color: #777; margin-top: 10px;"/>
          </View>
          <Choices name="selection_b_{{idx}}" toName="text_b_{{idx}}" choice="single" layout="vertical">
            <Choice value="select_b">Select Option B</Choice>
          </Choices>
        </View>
      </View>
    </View>
  </Repeater>
</View>
"""
